"""Back-of-envelope GPU cost for this week's runs. Run it before launching anything.

    uv run python scripts/estimate_cost.py
    uv run python scripts/estimate_cost.py --price-per-gpu-hour 6.25 --grpo-minutes 60

Wall-clock minutes are guesses for OLMo-2 1B on 2× B200 (vLLM on one GPU, policy on the
other) and include container start + model load. Replace them with what you actually see
after the smoke run — that is the point of doing the smoke run first.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-per-gpu-hour", type=float, default=6.25,
                    help="Modal B200 on-demand price listed on the CS336 site (Mar 2026); check modal.com/pricing")
    ap.add_argument("--gpus-per-job", type=int, default=2, help="modal_utils.GPU = 'B200:2'")
    ap.add_argument("--baseline-minutes", type=float, default=15, help="3 prompts x 1024 questions x <=512 tokens")
    ap.add_argument("--smoke-minutes", type=float, default=15, help="10 GRPO steps + 2 evals on 256 questions")
    ap.add_argument("--grpo-minutes", type=float, default=60, help="200 steps x 256 rollouts + 20 evals on 1024")
    ap.add_argument("--retry-factor", type=float, default=1.3, help="headroom for one failed / restarted job")
    ap.add_argument("--free-credit", type=float, default=30.0, help="Modal monthly free credit")
    args = ap.parse_args()

    jobs = {"baseline": args.baseline_minutes, "smoke": args.smoke_minutes, "grpo (1 seed)": args.grpo_minutes}
    total = 0.0
    print(f"{'job':<16}{'wall min':>10}{'GPU-hours':>12}{'cost $':>10}")
    for name, minutes in jobs.items():
        gpu_h = minutes / 60 * args.gpus_per_job
        cost = gpu_h * args.price_per_gpu_hour
        total += cost
        print(f"{name:<16}{minutes:>10.0f}{gpu_h:>12.2f}{cost:>10.2f}")
    padded = total * args.retry_factor
    print(f"{'total':<16}{'':>10}{'':>12}{total:>10.2f}")
    print(f"with x{args.retry_factor} headroom: ${padded:.2f}  "
          f"(after ${args.free_credit:.0f} free credit: ${max(0.0, padded - args.free_credit):.2f})")


if __name__ == "__main__":
    main()
