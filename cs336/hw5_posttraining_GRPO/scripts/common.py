"""Shared helpers for the baseline eval and GRPO training scripts (plumbing only)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

PROMPT_DIR = Path("cs336_alignment/prompts")

# prompt name -> (template file, reward fn, stop strings)
PROMPTS = {
    "r1_zero": ("r1_zero.prompt", r1_zero_reward_fn, ["</answer>"]),
    "r1_zero_three_shot": ("r1_zero_three_shot_gsm8k.prompt", r1_zero_reward_fn, ["</answer>"]),
    "question_only": ("question_only.prompt", question_only_reward_fn, None),
}


@dataclass
class Example:
    question: str
    answer: str  # just the final answer (after ####)


def load_gsm8k(path: str, n: int | None = None, seed: int = 0) -> list[Example]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    examples = [Example(r["question"], r["answer"].split("####")[-1].strip()) for r in rows]
    if n is not None and n < len(examples):
        random.Random(seed).shuffle(examples)
        examples = examples[:n]
    return examples


def load_prompt(name: str):
    """Returns (format_fn, reward_fn, stop)."""
    file, reward_fn, stop = PROMPTS[name]
    template = (PROMPT_DIR / file).read_text()
    return (lambda q: template.format(question=q)), reward_fn, stop


def sampling_params(n: int, seed: int, stop, temperature: float = 1.0, max_tokens: int = 512) -> dict:
    p = {"temperature": temperature, "max_tokens": max_tokens, "n": n, "seed": seed}
    if stop:
        p["stop"] = stop
        p["include_stop_str_in_output"] = True
    return p


class HFGenerator:
    """CPU / single-device stand-in for the vLLM server, for smoke tests only.

    Samples directly from the policy with HF generate, so it is always on-policy and
    needs no weight sync. Much slower than vLLM; use with a tiny model.
    """

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    def generate(self, prompts: list[str], params: dict) -> list[tuple[str, int]]:
        import torch

        out = []
        torch.manual_seed(params["seed"])
        for prompt in prompts:
            enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    do_sample=True,
                    temperature=params["temperature"],
                    max_new_tokens=params["max_tokens"],
                    num_return_sequences=params["n"],
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            for seq in gen:
                ids = seq[enc["input_ids"].shape[1]:]
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                for s in params.get("stop") or []:
                    if s in text:
                        text = text[: text.index(s) + len(s)]
                out.append((text, len(ids)))
        return out


class VLLMGenerator:
    """Thin wrapper over the course's VLLMServer (vLLM on one GPU, policy on the other)."""

    def __init__(self, model_id: str, gpu: int, seed: int):
        from cs336_alignment.vllm_utils import VLLMServer

        self.server = VLLMServer(model_id=model_id, gpu=gpu, seed=seed)
        self.server.start()

    def init_sync(self, policy_device: str):
        self.server.init_weight_sync(policy_device)

    def sync(self, policy):
        self.server.sync_policy_weights(policy)

    def generate(self, prompts: list[str], params: dict) -> list[tuple[str, int]]:
        comps = self.server.generate_completions(prompts, params)
        return [(c.text, len(c.token_ids)) for c in comps]


class Logger:
    """Writes metrics to <out_dir>/metrics.jsonl and, if enabled, to Weights & Biases."""

    def __init__(self, out_dir: str, use_wandb: bool, config: dict, project: str = "cs336-a5-grpo"):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(config, indent=2))
        self.wandb = None
        if use_wandb:
            import wandb

            self.wandb = wandb.init(project=project, config=config)

    def log(self, metrics: dict, step: int):
        clean = {
            k: (v.item() if hasattr(v, "numel") and v.numel() == 1 else v) for k, v in metrics.items()
        }
        clean = {k: v for k, v in clean.items() if isinstance(v, (int, float))}
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **clean}) + "\n")
        print(f"step {step}: " + ", ".join(f"{k}={v:.4g}" for k, v in clean.items()), flush=True)
        if self.wandb:
            self.wandb.log(clean, step=step)

    def log_rollouts(self, name: str, rows: list[dict], step: int):
        with open(self.dir / f"{name}.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps({"step": step, **r}) + "\n")
