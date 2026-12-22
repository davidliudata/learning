"""GRPO components for CS336 Assignment 5 (Reasoning RL) — YOUR implementation.

Every function below is a stub. Fill them in yourself; `tests/adapters.py` is already
wired to call them (see setup_workspace.sh), so `uv run pytest tests/test_grpo.py`
tells you which ones are done.

Suggested order (each one only depends on the ones above it):
    1. tokenize_prompt_and_output         handout §4.2.1   (1 pt)
    2. get_response_log_probs              handout §4.2.1   (1 pt)
    3. compute_rollout_rewards             handout §4.2.3   (1 pt)
    4. compute_group_normalized_rewards    handout §4.2.3 + §5 (GRPO / Dr. GRPO / MaxRL)
    5. compute_policy_gradient_loss        handout §4.2.3 + §6 (on-policy first, off-policy later)
    6. aggregate_loss_across_microbatch    handout §4.2.3 + §5.1
    7. grpo_train_step                     handout §4.2.4   (5 pts)

Notation used in the hints:  B = batch (number of responses), T = sequence length,
G = group_size, V = vocab size.
"""

from __future__ import annotations

from typing import Callable, Literal

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase


# --------------------------------------------------------------------------------------
# 1. Tokenization
# --------------------------------------------------------------------------------------
def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize prompt and output separately, concatenate, pad, and build a response mask.

    Returns a dict with "input_ids", "labels", "response_mask", each of shape
    (B, max_len - 1), where max_len is the longest prompt+output length in the batch.

    Things to get right (check each with a 2-example toy batch and print the tensors):
      - Why tokenize prompt and output *separately* instead of the joined string?
      - labels are input_ids shifted by one; the mask must line up with *labels*.
      - Which positions are 1 in the mask: prompt tokens? response tokens? padding?
      - What pad id does the tokenizer use, and does it matter for the mask?
    """
    
    prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]

    lens = [len(p) + len(o) for p, o in zip(prompt_ids, output_ids)]
    max_len = max(lens)
    batch_size = len(prompt_ids)
    full = torch.full((batch_size, max_len), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), dtype = torch.bool)
    for i, (p,o) in enumerate(zip(prompt_ids, output_ids)):
        full[i, :len(p) + len(o)] = torch.tensor(p + o)
        mask[i, len(p):len(p) + len(o)] = True
    # example:
# index:   0    1    2    3    4    5
# full:   "2"  "+"  "3"  "="  "5"  "<eos>"
#         └──── prompt ────┘  └─ response ─┘

    return {"input_ids": full[:, :-1],
            "labels": full[:,1:],
            "response_mask": mask[:,1:]}

# --------------------------------------------------------------------------------------
# 2. Per-token log-probs (and entropy)
# --------------------------------------------------------------------------------------
def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: Tensor,
    labels: Tensor,
    return_token_entropy: bool = False,
) -> dict[str, Tensor]:
    """Return {"log_probs": (B, T)} and optionally {"token_entropy": (B, T)}.

    log_probs[b, t] = log p_theta(labels[b, t] | input_ids[b, :t+1]).

    Things to get right:
      - Use a numerically stable log-softmax over the vocab (logits are (B, T, V)).
      - How do you pick out the log-prob of the label token at every position?
      - Entropy of the next-token distribution: -sum_v p log p, computed stably.
      - Memory: (B, T, V) is big for a real vocab — free what you don't need.
    """
    
    logits = model(input_ids).logits
    log_probs_all = torch.log_softmax(logits, dim=-1)

#     # pick the log-prob of actual label token 
#     After unsqueeze, the index is [[[1], [0]]], shape (1, 2, 1).
# gather picks entry 1 at position 0 (−0.4) and entry 0 at position 1 (−0.2), giving [[[-0.4], [-0.2]]], shape (1, 2, 1).
# After squeeze, you get [[-0.4, -0.2]], shape (1, 2). That's one log-prob per position.
    log_probs = torch.gather(log_probs_all, dim = -1, index=labels.unsqueeze(-1)).squeeze(-1) 
    out = {"log_probs": log_probs}
    if return_token_entropy:
        out["token_entropy"] = - (log_probs_all.exp()*log_probs_all).sum(dim=-1)

    return out



# --------------------------------------------------------------------------------------
# 3. Rewards
# --------------------------------------------------------------------------------------
def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[Tensor, dict[str, float]]:
    """Score every rollout. Returns (raw_rewards of shape (B,), metadata).

    reward_fn(response, ground_truth) returns {"reward", "format_reward", "answer_reward"}.
    metadata must at least contain the mean total reward and mean format reward.
    """
    rewards, fmt, ans = [], [], []
    for response, gt in zip(rollout_responses, repeated_ground_truths):
        r = reward_fn(response, gt)
        rewards.append(float(r["reward"]))
        fmt.append(float(r["format_reward"]))
        ans.append(float(r["answer_reward"]))
    raw_rewards = torch.tensor(rewards, dtype=torch.float32)
    n = max(len(rewards), 1)
    metadata = {
        "reward_mean": sum(rewards) / n,
        "format_reward_mean": sum(fmt) / n,
        "answer_reward_mean": sum(ans) / n,
    }
    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[Tensor, dict[str, float]]:
    """Turn raw rewards (B,) into advantages (B,) using per-group statistics.

    Variants you will need (handout §4.1 and §5):
      - GRPO:     baseline="mean", advantage_normalizer="std"
      - Dr. GRPO: baseline="mean", advantage_normalizer="none"
      - RFT:      baseline="none", advantage_normalizer="none"
      - MaxRL:    baseline="mean", advantage_normalizer="mean"

    Things to get right:
      - Responses for the same prompt are contiguous: group i = rows [i*G, (i+1)*G).
      - Which std does the test expect (biased vs unbiased)? Read the handout formula.
      - Where exactly does advantage_eps go?
      - Sanity check: a group where every response has the same reward → advantages?
    """
    grouped = raw_rewards.reshape(-1, group_size)  # (n_prompts, G); groups are contiguous
    mean = grouped.mean(dim=1, keepdim=True)

    if baseline == "mean":
        centered = grouped - mean
    elif baseline == "none":
        centered = grouped
    else:
        raise ValueError(f"unknown baseline {baseline!r}")

    if advantage_normalizer == "std":
        std = grouped.std(dim=1, keepdim=True)  # torch default (unbiased), as the handout says
        advantages = centered / (std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = centered / (mean + advantage_eps)
    elif advantage_normalizer == "none":
        advantages = centered
    else:
        raise ValueError(f"unknown advantage_normalizer {advantage_normalizer!r}")

    metadata = {
        "raw_reward_mean": raw_rewards.mean().item(),
        "raw_reward_std": raw_rewards.std().item() if raw_rewards.numel() > 1 else 0.0,
        "raw_reward_max": raw_rewards.max().item(),
        "raw_reward_min": raw_rewards.min().item(),
        # fraction of groups where every response got the same reward (zero learning signal)
        "frac_zero_std_groups": (grouped.std(dim=1) == 0).float().mean().item() if group_size > 1 else 1.0,
    }
    return advantages.reshape(-1), metadata


# --------------------------------------------------------------------------------------
# 4. Policy-gradient loss
# --------------------------------------------------------------------------------------
def compute_policy_gradient_loss(
    raw_rewards_or_advantages: Tensor,
    policy_log_probs: Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: Tensor | None = None,
    cliprange: float | None = None,
    response_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Per-token loss of shape (B, T) whose gradient is the (negated) PG estimator.

    Start with importance_reweighting_method="none" (on-policy, §4.2.3). Come back for
    "noclip", "grpo" (PPO-style token-level clipping) and "gspo" (sequence-level) in §6
    — those are optional for this week's plan.

    Things to get right:
      - advantages may arrive as (B,) or (B, 1); log-probs are (B, T). Broadcasting!
      - The loss is something you *minimize*, the objective is something you *maximize*.
      - In the off-policy case, why compute the ratio in log space?
    """
    adv = raw_rewards_or_advantages.reshape(-1, 1).to(policy_log_probs.dtype)  # (B, 1) broadcasts over T
    metadata: dict[str, Tensor] = {}

    if importance_reweighting_method == "none":
        # Gradient of -A * log pi is -A * grad log pi: the (negated) REINFORCE estimator.
        return -adv * policy_log_probs, metadata

    if old_log_probs is None:
        raise ValueError(f"old_log_probs is required for {importance_reweighting_method!r}")
    log_ratio = policy_log_probs - old_log_probs  # ratio in log space: no under/overflow

    if importance_reweighting_method == "noclip":
        ratio = torch.exp(log_ratio)
        return -adv * ratio, metadata

    if cliprange is None:
        raise ValueError(f"cliprange is required for {importance_reweighting_method!r}")

    if importance_reweighting_method == "grpo":
        ratio = torch.exp(log_ratio)  # token-level w_t, (B, T)
    elif importance_reweighting_method == "gspo":
        if response_mask is None:
            raise ValueError("response_mask is required for 'gspo'")
        m = response_mask.to(log_ratio.dtype)
        # geometric mean of token ratios = exp(mean of log-ratios over response tokens)
        seq_log_ratio = (log_ratio * m).sum(dim=-1, keepdim=True) / m.sum(dim=-1, keepdim=True).clamp_min(1.0)
        ratio = torch.exp(seq_log_ratio).expand_as(policy_log_probs)  # s, shared by all tokens
    else:
        raise ValueError(f"unknown importance_reweighting_method {importance_reweighting_method!r}")

    unclipped = adv * ratio
    clipped = adv * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    loss = -torch.minimum(unclipped, clipped)
    metadata["clipped"] = (clipped < unclipped)  # where the clipped branch was taken
    return loss, metadata


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: Tensor,
    mask: Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> Tensor:
    """Reduce (B, T) per-token losses to a scalar, counting only masked-in tokens.

      - "sequence": mean over each sequence's response tokens, then mean over sequences
        (standard GRPO — this is the length-normalization the Dr. GRPO paper criticizes).
      - "constant": sum over everything, divide by normalization_constant (Dr. GRPO).

    Sanity check: what happens to a sequence whose mask is all zeros?
    """
    m = mask.to(per_token_policy_gradient_loss.dtype)
    masked = per_token_policy_gradient_loss * m

    if loss_normalization == "sequence":
        # mean over each sequence's response tokens; an all-zero mask contributes 0, not NaN
        per_seq = masked.sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
        return per_seq.mean()
    if loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError("normalization_constant is required for 'constant'")
        return masked.sum() / normalization_constant
    raise ValueError(f"unknown loss_normalization {loss_normalization!r}")


# --------------------------------------------------------------------------------------
# 5. One optimizer step
# --------------------------------------------------------------------------------------
def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[Tensor, dict[str, Tensor | float]]:
    """Rewards → advantages → microbatched forward/backward → (clip) → optimizer step.

    Returns (loss_for_logging, metadata). Put the gradient norm *before clipping* and
    your reward / entropy stats into metadata — you'll plot them for the write-up.

    Things to get right (handout §4.2.4):
      - The rollout batch is split into gradient_accumulation_steps microbatches.
      - How should each microbatch's loss be scaled so the accumulated gradient equals
        the gradient of the full-batch loss?
      - Rewards/advantages are computed once for the whole batch (groups span
        microbatches only if you split carelessly — do they?).
      - zero_grad / clip / step happen once per call, not once per microbatch.
        (The tests also check that every param.grad is None when the call returns.)
      - Which tensors need gradients and which should be computed under no_grad?
    """
    device = next(model.parameters()).device
    batch_size = len(rollout_responses)
    if batch_size % gradient_accumulation_steps != 0:
        raise ValueError("rollout batch size must be divisible by gradient_accumulation_steps")
    micro = batch_size // gradient_accumulation_steps

    # 1. Rewards and advantages once, over the whole batch (groups stay intact).
    raw_rewards, reward_meta = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, adv_meta = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline=baseline, advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
    )

    # 2. Tokenize once so every microbatch (and old_log_probs) shares the same T.
    tok = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids = tok["input_ids"].to(device)
    labels = tok["labels"].to(device)
    response_mask = tok["response_mask"].to(device)
    advantages = advantages.to(device)
    if old_log_probs is not None:
        old_log_probs = old_log_probs.to(device)

    # 3. Microbatched forward/backward with gradient accumulation.
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    entropy_sum, n_resp_tokens, clipped_sum = 0.0, 0.0, 0.0
    for start in range(0, batch_size, micro):
        sl = slice(start, start + micro)
        out = get_response_log_probs(model, input_ids[sl], labels[sl], return_token_entropy=True)
        per_token_loss, pg_meta = compute_policy_gradient_loss(
            advantages[sl], out["log_probs"],
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=None if old_log_probs is None else old_log_probs[sl],
            cliprange=cliprange,
            response_mask=response_mask[sl],
        )
        loss = aggregate_loss_across_microbatch(
            per_token_loss, response_mask[sl],
            loss_normalization=loss_normalization, normalization_constant=normalization_constant,
        )
        # "sequence": the microbatch loss is a mean over its sequences, so weight it by
        # micro / batch_size to make the accumulated gradient equal the full-batch mean.
        # "constant": each microbatch loss is already sum / Z, so the sums simply add up.
        if loss_normalization == "sequence":
            loss = loss * (micro / batch_size)
        loss.backward()
        total_loss += loss.detach()

        with torch.no_grad():
            m = response_mask[sl].float()
            entropy_sum += (out["token_entropy"] * m).sum().item()
            n_resp_tokens += m.sum().item()
            if "clipped" in pg_meta:
                clipped_sum += (pg_meta["clipped"].float() * m).sum().item()

    # 4. Clip, step, and clear grads once per call.
    params = [p for p in model.parameters() if p.grad is not None]
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)  # returns the pre-clip norm
    else:
        grad_norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in params]))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    denom = max(n_resp_tokens, 1.0)
    metadata: dict[str, Tensor | float] = {
        **reward_meta,
        **adv_meta,
        "grad_norm": float(grad_norm),
        "token_entropy": entropy_sum / denom,
        "response_tokens_mean": n_resp_tokens / batch_size,
    }
    if importance_reweighting_method in ("grpo", "gspo"):
        metadata["clip_fraction"] = clipped_sum / denom
    return total_loss, metadata
