"""Problem (grpo_experiments_standard_on_policy): on-policy GRPO on GSM8K.

The RL math lives in cs336_alignment/grpo.py (your code). This script is the
orchestration around it: data, vLLM rollouts, weight sync, eval, logging.

GPU (2 GPUs: policy on cuda:0, vLLM on GPU 1), handout hyperparameters as defaults:
    uv run python scripts/train_grpo.py --out-dir runs/grpo_seed0 --wandb

Short GPU smoke test (~10 steps) before spending on the full run:
    uv run python scripts/train_grpo.py --num-rollout-steps 10 --eval-every 5 \
        --n-val 256 --out-dir runs/grpo_smoke

CPU smoke test of the loop itself (tiny model, HF sampling, no vLLM):
    uv run python scripts/train_grpo.py --backend hf --device cpu \
        --model-id runs/tiny_model --num-rollout-steps 2 --rollout-batch-size 8 \
        --group-size 4 --gradient-accumulation-steps 2 --max-tokens 16 --n-val 4 \
        --eval-every 1 --debug-random-reward --out-dir runs/cpu_smoke
"""

from __future__ import annotations

import argparse
import random
import time

import torch

from common import HFGenerator, Logger, VLLMGenerator, load_gsm8k, load_prompt, sampling_params
from cs336_alignment import grpo


def parse_args():
    ap = argparse.ArgumentParser()
    # model / data
    ap.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--prompt", default="r1_zero", choices=["r1_zero", "r1_zero_three_shot", "question_only"])
    ap.add_argument("--train-data", default="data/gsm8k/train.jsonl")
    ap.add_argument("--val-data", default="data/gsm8k/test.jsonl")
    ap.add_argument("--n-train", type=int, default=6400)
    ap.add_argument("--n-val", type=int, default=1024)
    # handout §4.3 suggested hyperparameters
    ap.add_argument("--num-rollout-steps", type=int, default=200)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--rollout-batch-size", type=int, default=256, help="responses, not prompts")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    # algorithm variant (defaults = standard GRPO)
    ap.add_argument("--baseline", default="mean", choices=["mean", "none"])
    ap.add_argument("--advantage-normalizer", default="std", choices=["std", "none", "mean"])
    ap.add_argument("--loss-normalization", default="sequence", choices=["sequence", "constant"])
    ap.add_argument("--normalization-constant", type=int, default=None)
    # logging / infra
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--log-rollouts-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--device", default="cuda:0", help="policy device")
    ap.add_argument("--vllm-gpu", type=int, default=1)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--out-dir", default="runs/grpo")
    ap.add_argument("--debug-random-reward", action="store_true",
                    help="smoke tests only: random 0/1 train rewards so advantages and grads are non-zero")
    return ap.parse_args()


def load_policy(model_id: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device.startswith("cuda"):
        from cs336_alignment.checkpoint import get_model_and_tokenizer

        return get_model_and_tokenizer(model_id, device)  # bf16 + flash-attention 2
    return AutoModelForCausalLM.from_pretrained(model_id).to(device), AutoTokenizer.from_pretrained(model_id)


def evaluate(gen, examples, fmt, reward_fn, stop, args, step) -> tuple[dict, list[dict]]:
    prompts = [fmt(ex.question) for ex in examples]
    params = sampling_params(n=1, seed=10_000 + step, stop=stop,
                             temperature=args.temperature, max_tokens=args.max_tokens)
    outs = gen.generate(prompts, params)
    rewards = [reward_fn(text, ex.answer) for (text, _), ex in zip(outs, examples)]
    metrics = {
        "val/reward": sum(r["reward"] for r in rewards) / len(rewards),
        "val/format_reward": sum(r["format_reward"] for r in rewards) / len(rewards),
        "val/response_tokens": sum(n for _, n in outs) / len(outs),
    }
    samples = [{"prompt": p, "response": t, "ground_truth": ex.answer, **r}
               for p, (t, _), ex, r in list(zip(prompts, outs, examples, rewards))[:8]]
    return metrics, samples


def main() -> None:
    args = parse_args()
    assert args.rollout_batch_size % args.group_size == 0
    assert args.rollout_batch_size % args.gradient_accumulation_steps == 0
    if args.loss_normalization == "constant" and args.normalization_constant is None:
        args.normalization_constant = args.max_tokens  # a common choice; set it explicitly if you prefer
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    train = load_gsm8k(args.train_data, args.n_train, seed=args.seed)
    val = load_gsm8k(args.val_data, args.n_val, seed=args.seed)
    fmt, reward_fn, stop = load_prompt(args.prompt)
    logger = Logger(args.out_dir, args.wandb, vars(args))
    train_reward_fn = reward_fn
    if args.debug_random_reward:
        def train_reward_fn(response, ground_truth):
            r = float(rng.random() < 0.5)
            return {"reward": r, "format_reward": r, "answer_reward": r}

    policy, tokenizer = load_policy(args.model_id, args.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.95), weight_decay=0.0)

    if args.backend == "vllm":
        gen = VLLMGenerator(args.model_id, gpu=args.vllm_gpu, seed=args.seed)
        gen.init_sync(args.device)
    else:
        gen = HFGenerator(policy, tokenizer)

    n_prompts = args.rollout_batch_size // args.group_size
    policy.eval()
    metrics, samples = evaluate(gen, val, fmt, reward_fn, stop, args, step=0)
    logger.log(metrics, step=0)
    logger.log_rollouts("val_samples", samples, step=0)

    for step in range(1, args.num_rollout_steps + 1):
        t0 = time.time()
        if args.backend == "vllm":
            gen.sync(policy)  # rollouts must come from the current policy (on-policy)

        batch = rng.sample(train, n_prompts)
        prompts = [fmt(ex.question) for ex in batch]
        params = sampling_params(n=args.group_size, seed=args.seed * 1_000_003 + step, stop=stop,
                                 temperature=args.temperature, max_tokens=args.max_tokens)
        policy.eval()
        outs = gen.generate(prompts, params)  # group_size completions per prompt, contiguous
        responses = [text for text, _ in outs]
        repeated_prompts = [p for p in prompts for _ in range(args.group_size)]
        repeated_answers = [ex.answer for ex in batch for _ in range(args.group_size)]
        t_rollout = time.time() - t0

        policy.train()
        loss, meta = grpo.grpo_train_step(
            model=policy,
            tokenizer=tokenizer,
            optimizer=optimizer,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            reward_fn=train_reward_fn,
            repeated_prompts=repeated_prompts,
            rollout_responses=responses,
            repeated_ground_truths=repeated_answers,
            group_size=args.group_size,
            baseline=args.baseline,
            advantage_normalizer=args.advantage_normalizer,
            loss_normalization=args.loss_normalization,
            normalization_constant=args.normalization_constant,
        )

        metrics = {"train/loss": loss, "train/response_tokens": sum(n for _, n in outs) / len(outs),
                   "time/rollout_s": t_rollout, "time/step_s": time.time() - t0}
        metrics.update({f"train/{k}": v for k, v in meta.items()})
        logger.log(metrics, step=step)

        if step % args.log_rollouts_every == 0:
            logger.log_rollouts("train_rollouts", [
                {"prompt": p, "response": r, "ground_truth": a}
                for p, r, a in list(zip(repeated_prompts, responses, repeated_answers))[: 2 * args.group_size]
            ], step=step)

        if step % args.eval_every == 0 or step == args.num_rollout_steps:
            if args.backend == "vllm":
                gen.sync(policy)
            policy.eval()
            metrics, samples = evaluate(gen, val, fmt, reward_fn, stop, args, step)
            logger.log(metrics, step=step)
            logger.log_rollouts("val_samples", samples, step=step)


if __name__ == "__main__":
    main()
