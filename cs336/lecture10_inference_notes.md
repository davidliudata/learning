# CS336 Lecture 10 — Inference

Source: [lecture_10.py](https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py) (Percy Liang, Spring 2026 — executable lecture). Notes are a summary; the numbers for Llama 2 13B come from re-running the lecture's own formulas.

Abbreviations (GRPO, KV, SFT, …) are spelled out in [GLOSSARY.md](GLOSSARY.md).

## Key figures

Diagrams below are my own sketches (Mermaid, renders on GitHub). The lecture's original figures are referenced in its `image(...)` calls — mostly from the [JAX Scaling Book inference chapter](https://jax-ml.github.io/scaling-book/inference/) and the cited papers.

| Lecture section | Classic figure (source) |
|---|---|
| `arithmetic_intensity_of_inference` | Naive vs KV-cached inference (Scaling Book) |
| `reduce_kv_cache_size` | MHA / GQA / MQA heads (Scaling Book), GQA speed & accuracy (Ainslie 2023), MLA schema and accuracy (DeepSeek-V2), cross-layer attention, Longformer local attention, DeepSeek-V4 attention |
| `quantization` | Number formats; AWQ schema |
| `model_pruning` | Prune + distill loop (NVIDIA Minitron) |
| `speculative_sampling` | Algorithm, speedups, Medusa vs EAGLE |
| `continuous_batching` | Static vs continuous batching (Orca) |
| `paged_attention` | Fragmentation, KV blocks, prefix sharing, copy-on-write (vLLM paper) |

**Two stages of inference**

```mermaid
flowchart LR
  P["Prompt (S tokens)"] --> PF["Prefill: process all prompt tokens in parallel<br/>compute-bound, sets TTFT"]
  PF --> KV[("KV cache in HBM<br/>per sequence, layer, KV head")]
  KV --> G["Generate 1 token<br/>memory-bound: read all weights + KV cache"]
  G -->|append new K,V| KV
  G --> O[Next token]
  O -->|repeat until EOS| G
```

**Speculative sampling**

```mermaid
flowchart LR
  D["Draft model (small) proposes k tokens"] --> T["Target model scores all k in one parallel pass"]
  T --> A{"Accept token i with prob min(1, q/p)"}
  A -->|accepted| N[Keep, check next]
  A -->|rejected| R["Resample from max(q - p, 0), stop"]
  N --> A
```

**PagedAttention (vLLM)**

```mermaid
flowchart LR
  subgraph Logical["Each request's logical KV cache"]
    r1[Request 1: blocks 0,1,2]
    r2[Request 2: blocks 0,1,3]
  end
  subgraph Physical["Physical GPU memory: fixed-size blocks"]
    b0[Block: shared system prompt]
    b1[Block: shared prompt cont.]
    b2[Block: req 1 tokens]
    b3[Block: req 2 tokens]
  end
  r1 --> b0
  r1 --> b1
  r1 --> b2
  r2 --> b0
  r2 --> b1
  r2 --> b3
```

## 1. Why inference matters

- Inference shows up everywhere: actual use (chat, code completion, agents, batch jobs), **evaluation**, and **RL** (sample many generations, then score them).
- Training is a one-time cost; inference is paid on every token. Agents make it worse — internal traces can grow without bound. *Tokens generated = compute spent.*
- Who does it: closed-model providers (OpenAI, Anthropic, Google), open-weight hosts (Together, Fireworks, Baseten, Groq, Cerebras…).
- Open-source engines: **vLLM** (PagedAttention, good default), **SGLang** (RadixAttention, good for agentic workloads), **TensorRT-LLM** (NVIDIA), **llama.cpp** (CPU / local).

**Metrics**

- **TTFT** (time to first token) — interactive apps; mostly determined by prefill.
- **Latency** (seconds/token) for one request — interactive apps.
- **Throughput** (tokens/second) across many requests — batch processing.

Training sees all tokens and parallelizes over the sequence; inference generates sequentially, so it's hard to keep the GPU busy.

## 2. Arithmetic intensity: why inference is memory-bound

**Matmul review**: X (B×D) @ W (D×F) does 2BDF FLOPs and moves ~2(BD + DF + BF) bytes (bf16). When B ≪ D, F, **intensity ≈ B**.

- H100: 989 TFLOP/s ÷ 3.35 TB/s ≈ **295 FLOPs/byte**.
- Compute-bound only if **B > ~295**. At B = 1 (matrix–vector) intensity is ~1 — and that's basically what decoding is.

**KV cache**: naive generation re-runs the whole history every step (O(T³) total). Instead, cache each token's keys and values per sequence, layer and KV head, and only compute the new token.

**Two stages**

| | MLP intensity | Attention intensity |
|---|---|---|
| Prefill (T = S) | B·S → easy to make compute-bound | S/2 → compute-bound |
| Generation (T = 1) | **B** → needs many concurrent requests | **< 1** → can't fix by batching |

- Attention intensity = S·T / (S + T). It has **no B**: in the MLP every sequence shares the same weights, but in attention each sequence has its **own** KV cache, so batching doesn't amortize anything.
- Bottom line: **prefill is compute-bound, generation is memory-bound.**

## 3. Latency vs throughput (Llama 2 13B on one H100)

Memory-bound model: each decode step reads all parameters + the whole KV cache.
latency ≈ (2·params + B · KV_per_seq) / bandwidth, throughput = B / latency.
KV_per_seq = S · K · H · L · 2 (K and V) · 2 bytes.

| Setup (S = 1024) | Memory | Latency / token | Throughput |
|---|---|---|---|
| MHA, B = 1 | ~27 GB | ~8 ms | ~125 tok/s |
| MHA, B = 64 | ~80 GB | ~24 ms | ~2.7k tok/s |
| MHA, B = 256 | ~241 GB (**doesn't fit** in 80 GB) | ~72 ms | ~3.6k tok/s |
| GQA K = 8, B = 64 | ~33 GB | ~10 ms | ~6.4k tok/s |
| GQA K = 8, B = 256 | ~66 GB (fits) | ~20 ms | ~13k tok/s |

- Bigger batch → **worse latency** (bigger KV cache to read) but **better throughput** (parameter reads amortized). That's the core trade-off.
- Easy scaling: M model replicas → same latency, M× throughput. Harder: shard model and KV cache.
- Use small batches in prefill for fast TTFT, large batches in decode for throughput.

## 4. Shrinking the KV cache (since memory is the bottleneck)

- **GQA**: N query heads share K KV heads (MHA: K = N; MQA: K = 1). KV cache shrinks by N/K → faster, bigger batches fit; accuracy close to MHA (Ainslie 2023).
- **MLA** (DeepSeek-V2): cache a compressed latent c = W_c·h and up-project to K, V when needed. 16,384 → 512 dims (+64 for RoPE, since MLA isn't RoPE-compatible = 576). In DeepSeek's tables MHA > GQA, and MLA is even slightly better than MHA while much cheaper.
- **Cross-layer attention (CLA)**: share KV across **layers** (like GQA shares across heads); improves the accuracy vs KV-size frontier.
- **Local / sliding-window attention**: only attend to recent tokens → KV cache independent of sequence length; effective context grows with depth. Can hurt accuracy, so **interleave** with global layers.
- **DeepSeek-V4** (1M context): compressed sparse attention (compress every m tokens into 1), DeepSeek sparse attention (top-k selection), heavily compressed attention.
- Further out: linear attention / state-space models (Mamba 2, GatedDeltaNet), diffusion LMs.

## 5. Lossy shortcuts

**Quantization** — fewer bytes → faster (memory-bound).

- fp32 (training states), **bf16** (inference default), **fp8** (H100; trainable if careful), **int8** (inference only), **int4** (cheaper, less accurate).
- **QAT**: simulate quantization during training; best quality, expensive.
- **PTQ**: calibrate scale / zero-point on sample data after training; cheap. **GPTQ** uses second-order (Hessian) info to compensate errors.
- **AWQ**: a few activation channels are huge; keep the ~0.1–1% of weights they hit in high precision. fp16 → int3: ~4× less memory, ~3.2× faster.

**Pruning + distillation** (NVIDIA Minitron): score importance of layers / heads / hidden dims on a small calibration set (~1024 samples), remove the unimportant ones, then distill the original model into the pruned one.

General recipe: define a faster architecture → initialize from the big model → "repair" with distillation.

## 6. Lossless shortcut: speculative sampling

- Insight: **checking is cheaper than generating** — the target model can score k tokens in one parallel (prefill-like) pass.
- A small **draft model p** proposes ~4 tokens; the **target model q** scores them; accept each with prob min(1, q/p); on rejection, resample from the residual max(q − p, 0) and stop.
- This is modified rejection sampling → outputs are an **exact sample from the target model**.
- Typical pairs: 70B target + 8B draft; 8B target + 1B draft. Make the draft close to the target via distillation.
- Better drafts: **Medusa** (extra heads predict several tokens in parallel), **EAGLE** (draft uses the target's hidden features).

## 7. Serving dynamic traffic

Live requests arrive at different times, share prefixes (system prompts, multiple samples), and have different lengths.

- **Continuous batching** (Orca): schedule at the iteration level — decode step by step and add new requests to the batch as they arrive. **Selective batching**: attention runs per sequence; non-attention ops concatenate all tokens ([3 + 9 + 5, H]) so ragged lengths need no padding.
- **PagedAttention** (vLLM): pre-allocating max-length KV per request wastes memory (internal + external fragmentation). Instead, split each sequence's KV cache into fixed-size, non-contiguous **blocks** (like OS paging). Shared prefixes point to the same blocks, with **copy-on-write** when they diverge.
- Other vLLM tricks: fused block-read + attention kernels, FlashAttention / FlashDecoding, CUDA graphs to cut launch overhead.

## 8. Takeaways

1. Inference matters for products, evaluation and RL, and behaves differently from training: **memory-bound and dynamic**.
2. Decode is bound by reading weights + KV cache, so **KV cache size is the main lever** (GQA, MLA, CLA, local attention).
3. Batching trades latency for throughput; prefill and decode want different batch sizes.
4. Lossy tools: quantization, pruning + distillation. Lossless: speculative sampling.
5. Systems ideas (paging, speculative execution) make serving efficient — vLLM / SGLang.

## Interview angles

- *Why is decoding memory-bound?* Each token needs a full read of weights + KV cache for ~2 FLOPs per parameter; intensity ≈ B for MLPs and < 1 for attention, far below H100's ~295.
- *KV cache size formula?* 2 (K,V) × layers × KV heads × head_dim × seq_len × batch × bytes. E.g. Llama 2 13B, S = 1024, bf16: ~0.8 GB per sequence with MHA.
- *GQA vs MQA vs MLA?* Fewer KV heads (GQA/MQA) or a low-rank latent (MLA) → smaller cache → bigger batches, higher throughput.
- *Why doesn't batching help attention?* Each sequence has its own KV cache; nothing shared to amortize.
- *How does speculative decoding stay exact?* Rejection sampling with residual distribution max(q − p, 0).
- *What does vLLM do?* PagedAttention (block-based KV, prefix sharing, copy-on-write) + continuous batching.
- *Tie-in:* the KV-cache exercise (nanoGPT + KV cache, logits match full recompute) and A5's use of vLLM for GRPO rollouts.
