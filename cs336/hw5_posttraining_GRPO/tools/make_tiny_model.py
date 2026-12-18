"""Build a tiny random GPT-2 + byte-level BPE tokenizer for CPU smoke tests (no downloads).

    uv run python tools/make_tiny_model.py --out runs/tiny_model

The model is random, so rewards will be ~0 — the point is only to exercise the
train/eval loop end-to-end on CPU before paying for GPUs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/tiny_model")
    ap.add_argument("--data", default="data/gsm8k/train.jsonl")
    ap.add_argument("--vocab-size", type=int, default=1000)
    args = ap.parse_args()

    texts = []
    for line in Path(args.data).read_text().splitlines()[:2000]:
        row = json.loads(line)
        texts += [row["question"], row["answer"]]
    texts += [p.read_text() for p in Path("cs336_alignment/prompts").glob("*.prompt")]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=args.vocab_size, special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>",
                                     pad_token="<|endoftext|>")

    cfg = GPT2Config(vocab_size=len(hf_tok), n_positions=2048, n_embd=64, n_layer=2, n_head=2,
                     bos_token_id=hf_tok.eos_token_id, eos_token_id=hf_tok.eos_token_id,
                     pad_token_id=hf_tok.pad_token_id)
    model = GPT2LMHeadModel(cfg)
    model.save_pretrained(args.out)
    hf_tok.save_pretrained(args.out)
    print(f"saved tiny model ({sum(p.numel() for p in model.parameters()):,} params) to {args.out}")


if __name__ == "__main__":
    main()
