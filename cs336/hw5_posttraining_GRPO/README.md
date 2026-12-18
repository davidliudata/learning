# CS336 A5 — Post-training with GRPO (core only)

Self-study run of [Stanford CS336 Assignment 5](https://github.com/stanford-cs336/assignment5-alignment) (Spring 2026):
GRPO on **OLMo-2-0425-1B** for **GSM8K**. Scope is cut to the core so it fits this week
(see `cs336/lecture16_rlvr_notes.md` and `lecture15_post_training_notes.md` for the theory).

| # | Task | Where | Due |
|---|---|---|---|
| 1 | Implement the GRPO components, pass `tests/test_grpo.py` (CPU) | `cs336_alignment/grpo.py` | **Fri 12/18** |
| 2 | Written derivations: variance & baselines, length normalization, RFT, MaxRL, off-policy | `WRITEUP.md` §3 | Wed 12/23 |
| 3 | GPU: prompting baseline + one standard on-policy GRPO run (estimate cost first) | `scripts/` | **Fri 12/18** |

Skipped on purpose: LR sweep, prompt ablation, variant comparison runs, off-policy runs, 4 seeds, `try_your_own`.

## What's in this folder

```
cs336_alignment/grpo.py    YOUR code: 7 stubs with docstrings + "things to get right" (no solutions)
scripts/train_grpo.py      GRPO orchestration: vLLM rollouts, weight sync, eval, logging (calls grpo.py)
scripts/eval_baseline.py   prompting baselines: question_only / r1_zero / r1_zero_three_shot + categories
scripts/common.py          data loading, prompts, vLLM + HF (CPU) generators, metrics logger
scripts/modal_run.py       launches baseline / smoke / full GRPO on Modal (2x B200)
scripts/estimate_cost.py   back-of-envelope GPU cost — run before launching anything
tools/wire_adapters.py     points the 7 GRPO adapters in tests/adapters.py at grpo.py
tools/make_tiny_model.py   tiny random GPT-2 + tokenizer for CPU smoke tests (no downloads)
setup_workspace.sh         clones the official repo and drops all of the above in
WRITEUP.md                 deliverables template (baseline table, GRPO plots/notes, derivations)
```

The official repo (handout PDF, tests, grader, vLLM utils, data) is **not** copied here —
`setup_workspace.sh` clones it into `work/` (git-ignored).

## 1. Setup and unit tests (CPU)

```bash
bash setup_workspace.sh                 # -> work/assignment5-alignment
cd work/assignment5-alignment
uv run pytest tests/test_grpo.py        # 19 tests; all fail with NotImplementedError at first
uv run pytest -k tokenize               # work one function at a time
```

- Implement in this order: tokenize → log-probs → rollout rewards → group-normalized rewards
  → policy-gradient loss (on-policy first) → aggregate loss → train step.
- Must-pass for this week: the 7 on-policy tests + `test_grpo_train_step_standard_on_policy`.
  The off-policy / GSPO / variant tests are bonus.
- The snapshot tests are sensitive to library versions: use `uv sync` (pinned torch 2.10 /
  transformers 5.7) and don't upgrade packages, or the train-step tests fail with a
  ~0.09 parameter mismatch even when your code is right.
- Debug with toy inputs: print shapes, check a group with identical rewards, check a
  sequence whose mask is all zeros.
- When your code lives in `work/…/cs336_alignment/grpo.py`, copy it back here and commit.

## 2. CPU smoke test of the training loop

Once the tests pass, run the full loop on a tiny random model (no GPU, no vLLM):

```bash
uv run python scripts/train_grpo.py --backend hf --device cpu --model-id runs/tiny_model \
    --num-rollout-steps 2 --rollout-batch-size 8 --group-size 4 --gradient-accumulation-steps 2 \
    --max-tokens 16 --n-val 4 --eval-every 1 --debug-random-reward --out-dir runs/cpu_smoke
```

Expect non-zero `train/loss` and `train/grad_norm` (the random reward makes advantages
non-zero). Rewards on the real task stay ~0 — the model is random.

## 3. GPU runs (Modal, 2x B200 per job)

```bash
uv sync                                  # now including flash-attn / vLLM extras
uv run python scripts/estimate_cost.py   # ~$19 (~$24 with headroom) at $6.25/GPU-h — check current pricing
```

One-time Modal setup:
1. `uv run modal setup` (log in; new accounts get monthly free credit).
2. Create a Modal secret named `wandb` holding `WANDB_API_KEY` (container disks are wiped, so
   metrics must go to W&B).
3. Set `SUNET_ID` in `cs336_alignment/modal_utils.py` to any short id.
4. `mkdir -p experiments` (mounted by `modal_utils`).

Then, in order, checking each result before the next:

```bash
uv run modal run scripts/modal_run.py --job baseline   # ~15 min: accuracy + categories for 3 prompts
uv run modal run scripts/modal_run.py --job smoke      # ~15 min: 10 steps — rewards/grad norms sane?
uv run modal run scripts/modal_run.py --job grpo       # ~1 h: 200 steps, handout hyperparameters, seed 0
```

Re-run `estimate_cost.py --grpo-minutes <observed>` after the smoke job.
Target from the handout: final validation accuracy ≥ 25% (they average over 4 seeds; we run 1).

Default hyperparameters (handout §4.3): 6400 train / 1024 val examples, 200 rollout steps,
lr 1e-5, rollout batch 256 = 32 prompts × group 8, grad-accum 32, temperature 1.0,
max 512 tokens, grad-norm clip 1.0, AdamW(β = 0.9, 0.95, wd 0), r1_zero prompt, eval every 10 steps.

## Metrics to log / plot (handout §4.3)

loss, gradient norm, token entropy, train reward (total, format), val reward (total, format),
val response length — all already emitted by `train_grpo.py` *if* your `grpo_train_step`
returns them in `metadata` (`grad_norm`, `token_entropy`, reward means).
