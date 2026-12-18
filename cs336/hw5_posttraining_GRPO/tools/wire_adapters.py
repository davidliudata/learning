"""Point the GRPO adapters in tests/adapters.py at cs336_alignment/grpo.py.

Only the 7 GRPO adapters are touched; DPO / SFT / safety adapters are left alone.
Run from the root of the official assignment5-alignment checkout:

    python tools/wire_adapters.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ADAPTERS = Path("tests/adapters.py")

# adapter name -> function in cs336_alignment.grpo (same arguments, same order)
WIRING = {
    "run_tokenize_prompt_and_output": "tokenize_prompt_and_output",
    "run_get_response_log_probs": "get_response_log_probs",
    "run_compute_rollout_rewards": "compute_rollout_rewards",
    "run_compute_group_normalized_rewards": "compute_group_normalized_rewards",
    "run_compute_policy_gradient_loss": "compute_policy_gradient_loss",
    "run_aggregate_loss_across_microbatch": "aggregate_loss_across_microbatch",
    "run_grpo_train_step": "grpo_train_step",
}


def main() -> None:
    if not ADAPTERS.exists():
        sys.exit("Run this from the root of the assignment5-alignment checkout.")
    src = ADAPTERS.read_text()

    for adapter, target in WIRING.items():
        if f"grpo.{target}(" in src:
            print(f"already wired: {adapter}")
            continue
        # The adapter's def ... up to its own `raise NotImplementedError`
        # (never crossing into the next `def`).
        m = re.search(
            rf"def {adapter}\((?P<params>[^)]*)\)\s*->(?:(?!\ndef ).)*?\n    raise NotImplementedError\n",
            src,
            flags=re.S,
        )
        if m is None:
            sys.exit(f"could not find an unimplemented {adapter} in {ADAPTERS}")
        names = [a.arg for a in ast.parse(f"def f({m.group('params')}): pass").body[0].args.args]
        call = f"    return grpo.{target}(" + ", ".join(f"{n}={n}" for n in names) + ")\n"
        start = m.end() - len("    raise NotImplementedError\n")
        src = src[:start] + call + src[m.end():]
        print(f"wired: {adapter} -> grpo.{target}")

    if "from cs336_alignment import grpo" not in src:
        src = src.replace(
            "from transformers import PreTrainedTokenizerBase\n",
            "from transformers import PreTrainedTokenizerBase\n\nfrom cs336_alignment import grpo\n",
            1,
        )
    ADAPTERS.write_text(src)


if __name__ == "__main__":
    main()
