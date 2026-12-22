"""Problem (prompting_baselines): evaluate OLMo-2-0425-1B on GSM8K with 3 prompts.

For each prompt it reports accuracy and the 3 categories the handout asks for:
  (1) format 1, answer 1   (2) format 1, answer 0   (3) format 0, answer 0
and dumps every generation to <out_dir>/<prompt>.jsonl so you can read examples
for the write-up (how many category-2/3 answers are actually correct?).

GPU (vLLM):   uv run python scripts/eval_baseline.py --out-dir runs/baseline
CPU smoke:    uv run python scripts/eval_baseline.py --backend hf \
                  --model-id runs/tiny_model --n-examples 4 --max-tokens 16
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import HFGenerator, VLLMGenerator, load_gsm8k, load_prompt, sampling_params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--data", default="data/gsm8k/test.jsonl")
    ap.add_argument("--n-examples", type=int, default=1024, help="handout: evaluate on >= 1024")
    ap.add_argument("--prompts", default="question_only,r1_zero,r1_zero_three_shot")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", default="runs/baseline")
    ap.add_argument("--print-examples", type=int, default=3, help="examples per category echoed to stdout")
    args = ap.parse_args()

    examples = load_gsm8k(args.data, args.n_examples, seed=args.seed)
    if args.backend == "vllm":
        gen = VLLMGenerator(args.model_id, gpu=args.gpu, seed=args.seed)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        gen = HFGenerator(
            AutoModelForCausalLM.from_pretrained(args.model_id),
            AutoTokenizer.from_pretrained(args.model_id),
        )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in args.prompts.split(","):
        fmt, reward_fn, stop = load_prompt(name)
        prompts = [fmt(ex.question) for ex in examples]
        params = sampling_params(n=1, seed=args.seed, stop=stop, max_tokens=args.max_tokens)
        outputs = gen.generate(prompts, params)

        cats, rows = Counter(), []
        for ex, prompt, (text, n_tok) in zip(examples, prompts, outputs):
            r = reward_fn(text, ex.answer)
            cat = 1 if r["answer_reward"] == 1 else (2 if r["format_reward"] == 1 else 3)
            cats[cat] += 1
            rows.append({"category": cat, "ground_truth": ex.answer, "response": text,
                         "response_tokens": n_tok, "prompt": prompt, **r})
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        n = len(rows)
        summary[name] = {
            "accuracy": cats[1] / n,
            "cat1_format1_answer1": cats[1],
            "cat2_format1_answer0": cats[2],
            "cat3_format0_answer0": cats[3],
            "mean_response_tokens": sum(r["response_tokens"] for r in rows) / n,
        }
        print(name, json.dumps(summary[name]), flush=True)
        # Modal wipes the container disk, so also print a few examples per category to the log.
        for c in (1, 2, 3):
            for row in [r for r in rows if r["category"] == c][: args.print_examples]:
                print(f"[{name} cat{c}] gt={row['ground_truth']!r} response={row['response'][:400]!r}",
                      flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
