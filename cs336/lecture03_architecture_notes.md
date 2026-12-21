# CS336 Lecture 3 — LM Architecture and Hyperparameters

Source: [lecture_03.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) (Tatsu Hashimoto, Spring 2026). Notes are a summary; some equations are written out in standard form because the slides' math is partly in images.

Abbreviations (GRPO, KV, SFT, …) are spelled out in [GLOSSARY.md](GLOSSARY.md).

Theme: the best way to learn is hands-on; the second best is to learn from what the many released LLMs have converged on.

## Key figures

Diagrams below are my own sketches (Mermaid, renders on GitHub). For the original figures, see the slides: [lecture_03.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf).

| Slide page | Classic figure |
|---|---|
| p.3 | Original transformer block |
| p.10 | Pre-norm vs post-norm (Xiong 2020) |
| p.16 | FLOPs vs memory-bound ops — why RMSNorm still matters (Ivanov 2023) |
| p.24–25 | GLU variants beat ReLU/GeLU (Shazeer 2020; Narang 2020) |
| p.32–34 | RoPE: rotating word vectors by position |
| p.40 | d_ff / d_model basin (Kaplan 2020) |
| p.46 | Aspect-ratio scaling (Kaplan 2020; Tay 2021) |
| p.61–63 | MQA / GQA diagrams and quality hit |
| p.65–66 | Interleaved full + sliding-window attention (Command A, Gemma 4, OLMo 3) |

**Pre-norm vs post-norm block** — pre-norm keeps the residual path (x → + → +) free of norms.

```mermaid
flowchart LR
  subgraph PRE["Pre-norm (LLaMA and most modern LMs)"]
    direction TB
    b1[x] --> b2[RMSNorm] --> b3[Attention]
    b1 --> b4((+))
    b3 --> b4
    b4 --> b5[RMSNorm] --> b6[SwiGLU FFN]
    b4 --> b7((+))
    b6 --> b7 --> b8[out]
  end
  subgraph POST["Post-norm (original, BERT)"]
    direction TB
    a1[x] --> a2[Attention]
    a1 --> a3((+))
    a2 --> a3 --> a4[LayerNorm] --> a5[FFN]
    a4 --> a6((+))
    a5 --> a6 --> a7[LayerNorm] --> a8[out]
  end
```

**SwiGLU FFN** — FFN(x) = (Swish(xW1) ⊗ xV) W2; d_ff shrunk to ~8/3 · d_model.

```mermaid
flowchart LR
  x[x] --> g["x W1 then Swish"]
  x --> v["x V (gate)"]
  g --> m(("elementwise x"))
  v --> m
  m --> w["W2"] --> y[FFN out]
```

**MHA vs GQA vs MQA** — fewer KV heads → smaller KV cache at decode time.

```mermaid
flowchart TB
  subgraph MQA["MQA: all query heads share 1 KV"]
    m1[Q1] --- mk[KV]
    m2[Q2] --- mk
    m3[Q3] --- mk
    m4[Q4] --- mk
  end
  subgraph GQA["GQA: query heads share KV in groups"]
    g1[Q1] --- gk1[KV1]
    g2[Q2] --- gk1
    g3[Q3] --- gk2[KV2]
    g4[Q4] --- gk2
  end
  subgraph MHA["MHA: 1 KV head per query head"]
    q1[Q1] --- k1[KV1]
    q2[Q2] --- k2[KV2]
    q3[Q3] --- k3[KV3]
    q4[Q4] --- k4[KV4]
  end
```

## 1. Original vs modern transformer

| Component | Original transformer (2017) | Modern "LLaMA-like" default |
|---|---|---|
| Norm placement | Post-norm | **Pre-norm** (norm before each sub-block, off the residual path) |
| Norm type | LayerNorm | **RMSNorm** |
| Position | Sine/cosine, added to embeddings | **RoPE** (rotary), applied to Q and K |
| FFN activation | ReLU | **SwiGLU** |
| Bias terms | Yes | **None** in linear layers or norms |
| Block layout | Serial (attention then MLP) | Still serial (mostly) |

Dense model releases in 2024–2025 mostly converge on this LLaMA-like recipe, with recent additions like QK-norm and hybrid / interleaved attention.

## 2. Normalization

**Pre-norm vs post-norm** — the one thing almost everyone agrees on.

- Put the norm so it **doesn't touch the main residual stream**. Almost all modern LMs use pre-norm (BERT was post-norm; OPT-350M is an odd exception).
- Why: better gradient propagation and fewer gradient spikes (Xiong 2020; Salazar & Nguyen 2019). Originally sold as "removes the need for warmup"; today the point is **stability and larger learning rates** for big models.
- New twist: **"double norm"** — also add a norm *after* the sub-block but outside the residual stream (Grok, Gemma 2). OLMo 2 uses only this non-residual post-norm.

**LayerNorm vs RMSNorm**

- LayerNorm: subtract mean, divide by std, scale γ and bias β (GPT-1/2/3, OPT, BLOOM).
- RMSNorm: y = x / sqrt(mean(x²) + ε) · γ — no mean subtraction, no bias (LLaMA family, PaLM, Chinchilla, T5).
- Why RMSNorm? Fewer ops and parameters. But norms are a tiny share of FLOPs, so why care? **FLOPs are not runtime**: norms are memory-bound, so cutting data movement still saves wall-clock time. Some papers also see small quality gains.

**Dropping bias terms** — most modern transformers have no biases (FFN(x) = σ(xW₁)W₂). Reasons: memory and **optimization stability**.

## 3. Activations and FFN

- **ReLU**: max(0, xW₁)W₂ — original transformer, T5, Gopher, Chinchilla, OPT.
- **GeLU**: x·Φ(x) — GPT-1/2/3, GPT-J, GPT-NeoX, BLOOM.
- **Gated linear units (*GLU)**: multiply the activation elementwise by an extra linear projection:
  FFN(x) = (act(xW₁) ⊗ xV) W₂ — one extra weight matrix V.
  - **SwiGLU** (Swish = x·sigmoid(x)): LLaMA 1/2/3, PaLM, Mistral, OLMo — most models after 2023.
  - **GeGLU**: T5 v1.1, mT5, LaMDA, Phi-3, Gemma 2/3/4.
- Gated models shrink d_ff by 2/3 to keep parameter count the same.
- Evidence: GLUs give **consistent gains** (Shazeer 2020; Narang 2020). Not strictly required (GPT-3 works without), but now consensus. Outlier: Nemotron-340B uses squared ReLU.

**Serial vs parallel blocks** — GPT-J, PaLM, GPT-NeoX (and Cohere Command A/R+, Falcon 2) compute attention and MLP in parallel from the same input, sharing the norm and fusing matmuls. Most models still use serial blocks.

## 4. Position embeddings

- **Sine/cosine** (original), **absolute learned** (GPT-1/2/3, OPT), **relative bias in attention** (T5, Gopher, Chinchilla), **RoPE** (GPT-J, PaLM, LLaMA, most 2024+ models).
- **Goal**: attention scores should depend only on **relative** position: ⟨f(x, i), f(y, j)⟩ = g(x, y, i − j). Sine and absolute embeddings have non-relative cross terms; relative-bias methods aren't an inner product.
- **RoPE idea**: inner products are invariant to rotation, so encode position by **rotating** the vector. Pair up coordinates and rotate each 2-D pair by angle i·θ_k (different frequency per pair, like complex-number multiplication).
- Implementation: multiply **queries and keys** by cos/sin at **every attention layer** (not added once to the input embedding). It's multiplicative, so no cross terms.
- Variant: Gemma 4 rotates only part of the dimensions (partial RoPE).

## 5. Hyperparameters (surprisingly consistent)

**FFN size**

- d_ff = **4 · d_model** is the classic default.
- For GLU models, d_ff ≈ **8/3 · d_model ≈ 2.67×** (LLaMA 70B 2.68, Qwen 14B 2.67, DeepSeek 67B 2.68; Mistral 7B and LLaMA-2 70B ~3.5; PaLM 4).
- Exception: T5-11B used **64×** (d_ff 65,536, d_model 1,024) — it works, but T5 v1.1 went back to a standard 2.5× GeGLU, suggesting 64× was suboptimal.
- Kaplan et al. 2020: there's a flat **basin of good ratios from roughly 1 to 10**.

**Heads**

- Most models set **num_heads × head_dim = d_model** (ratio ≈ 1: GPT-3, LLaMA-2, T5 v1.1). Some Google models break it (T5 16×, LaMDA 2×, PaLM 1.48×). Little hard evidence either way.

**Aspect ratio (depth vs width)**

- d_model / n_layers is mostly **~100–200** (GPT-3/OPT/Mistral/Qwen/OLMo 3 ≈ 128; LLaMA ≈ 102; PaLM ≈ 156). Outliers: Gemma 4 ≈ 61, T5-11B ≈ 33.
- The quality basin is wide; **systems concerns decide**: very deep models are harder to parallelize and have higher latency.

**Vocabulary**

- Monolingual: **30–50k** (GPT-2/3 50,257; LLaMA 32,000; T5 32,128).
- Multilingual / production: **100–250k+** (GPT-4 ~100k, DeepSeek 100k, Qwen 152k, PaLM 256k, mT5 250k, Gemma 4 ~262k).

**Regularization**

- Arguments against: trillions of tokens, more data than parameters, single pass over the data.
- Practice: older models used dropout 0.1; **newer models mostly drop dropout** and keep **weight decay (~0.1)**.
- Why weight decay then? Not to prevent overfitting — it **interacts with the learning-rate schedule** (e.g. cosine decay) and improves optimization (Andriushchenko 2023).

## 6. Stability tricks

Loss spikes come mostly from **softmaxes** (exponentials, division).

- **z-loss** on the output softmax: add a penalty on log Z (the log of the softmax normalizer, pushing it toward 0) so logits don't drift. Used by PaLM, Baichuan 2, DCLM, OLMo 2/3.
- **QK-norm**: RMS/LayerNorm the queries and keys before the attention softmax. From vision/multimodal models; now in DCLM, OLMo 2/3, Gemma 2/4, Qwen 3.
- **Logit soft-capping**: cap logits smoothly with tanh (cap · tanh(logits/cap)). Prevents blow-ups but may cost some quality.

## 7. Attention variants

**Why KV heads matter at inference**

- In training (full sequence in parallel), attention has high arithmetic intensity — GPUs stay busy.
- In generation, you decode one token at a time and re-read the **KV cache** each step. Arithmetic intensity is roughly O(n/d + 1/b)⁻¹ — poor unless batches are large, sequences short, or the model is wide. Memory movement dominates.

**MQA / GQA**

- **MQA**: many query heads, **one shared K/V head** → KV cache shrinks by ~h×. Small perplexity hit (Shazeer 2019).
- **GQA**: groups of query heads share K/V heads — a knob between quality and inference cost. Low or no quality hit (Ainslie 2023). Standard today.
- **MLA** (multi-head latent attention, DeepSeek V2): compress K/V into a low-rank latent.

**Sparse / sliding-window attention**

- Full attention is quadratic in length. Sparse or sliding-window attention (SWA) trades expressiveness for cost (GPT-3, Mistral, GPT-OSS, Gemma 4).
- Current standard: **interleave** full and local attention layers. E.g. Cohere Command A: every 4th layer is full attention with no position embedding (NoPE) for long-range, the rest are RoPE + SWA for short-range. Similar patterns in LLaMA 4, Gemma 3/4, OLMo 3; Qwen 3.5 / Qwen 3 Next mix in linear-attention / SSM-style layers (next lecture).

## 8. Takeaways

1. Most of the architecture is **consensus**: pre-norm, RMSNorm, no biases, SwiGLU, RoPE, GQA.
2. Hyperparameters are **conservative and consistent**: d_ff ≈ 4× (8/3× for GLU), head_dim × heads = d_model, d_model/n_layers ≈ 100–200, vocab 32k–250k.
3. Real differences between models: position embeddings, activations, tokenization — and newer stability and efficiency tricks (QK-norm, z-loss, interleaved local/global attention).
4. "FLOPs aren't runtime": memory movement explains choices like RMSNorm and GQA.

## Interview angles

- *Why pre-norm?* Keeps the residual stream clean → stable gradients, allows larger LR, fewer spikes.
- *Why RMSNorm if norms are a tiny fraction of FLOPs?* Norms are memory-bound; less data movement = real wall-clock savings.
- *Explain RoPE.* Rotate Q/K pairs by position-dependent angles so q·k depends only on relative position; applied at every layer, multiplicative.
- *Why d_ff = 8/3 · d_model with SwiGLU?* The extra gate matrix V; shrink d_ff to keep parameters equal to a 4× ReLU FFN.
- *Why GQA?* Decoding is memory-bound on the KV cache; fewer KV heads → smaller cache, higher throughput, little quality loss. (Ties to the KV-cache exercise in the prep plan.)
- *Why weight decay if not for overfitting?* It shapes optimization dynamics together with the LR schedule.
- *How to stabilize training?* z-loss, QK-norm, logit soft-capping, pre-norm, no biases.
