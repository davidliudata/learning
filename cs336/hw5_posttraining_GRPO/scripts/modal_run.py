"""Launch the two GPU jobs on Modal (2× B200 per container, per cs336_alignment/modal_utils.py).

Before the first run (see README "GPU runs"):
  1. Set SUNET_ID in cs336_alignment/modal_utils.py to any short id (e.g. your GitHub name).
  2. `uv run modal setup` and create a Modal secret named "wandb" with WANDB_API_KEY.
  3. `mkdir -p experiments` (modal_utils mounts that folder).
  4. `uv run python scripts/estimate_cost.py` and check the number.

Jobs (run them in this order and look at the output of each before the next):
  uv run modal run scripts/modal_run.py --job baseline   # prompting baselines, 3 prompts
  uv run modal run scripts/modal_run.py --job smoke      # 10 GRPO steps: does val reward move?
  uv run modal run scripts/modal_run.py --job grpo       # full 200-step standard GRPO, 1 seed

Container disks are wiped after each job, so metrics live in W&B (and in the Modal logs).
"""

from __future__ import annotations

from cs336_alignment.modal_utils import app, submit_commands

PY = ["python", "-u"]

JOBS = {
    "baseline": lambda seed: [PY + ["scripts/eval_baseline.py", "--seed", str(seed), "--out-dir", "runs/baseline"]],
    "smoke": lambda seed: [PY + ["scripts/train_grpo.py", "--num-rollout-steps", "10", "--eval-every", "5",
                                "--n-val", "256", "--seed", str(seed), "--wandb", "--out-dir", "runs/grpo_smoke"]],
    "grpo": lambda seed: [PY + ["scripts/train_grpo.py", "--seed", str(seed), "--wandb",
                               "--out-dir", f"runs/grpo_seed{seed}"]],
}


@app.local_entrypoint()
def main(job: str = "smoke", seed: int = 0) -> None:
    if job not in JOBS:
        raise SystemExit(f"--job must be one of {list(JOBS)}")
    submit_commands(JOBS[job](seed))
