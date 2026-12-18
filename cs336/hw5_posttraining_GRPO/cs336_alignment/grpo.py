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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError
