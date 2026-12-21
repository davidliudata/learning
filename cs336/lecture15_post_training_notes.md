# CS336 Lecture 15 — After Pretraining: Mid/Post-training (SFT + RLHF)

Source: [lecture_15.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) (Tatsu Hashimoto, Spring 2026). Notes are a summary; equations are written out in standard form because most of the slides' math is in images.

Abbreviations (GRPO, KV, SFT, …) are spelled out in [GLOSSARY.md](GLOSSARY.md).

## Key figures

Diagrams below are my own sketches (Mermaid, renders on GitHub). For the original figures, see the slides: [lecture_15.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf).

| Slide page | Classic figure |
|---|---|
| p.6, p.31 | InstructGPT 3-step pipeline: SFT → reward model → PPO (Ouyang 2022) |
| p.17 | Length bias in preference evals (Dubois 2023) |
| p.20 | Fine-tuning on unknown facts → more hallucination (Gekhman 2023) |
| p.26 | ~500 safety examples are enough |
| p.30 | Midtraining / two-phase training (MiniCPM) |
| p.33 | Generator–verifier gap in summarization |
| p.43–44 | Annotator demographics and style effects |
| p.48 | Length effects of RLHF |
| p.56–58 | DPO derivation and gradient |
| p.63 | Reward over-optimization curves |
| p.64 | Calibration lost after RLHF |

**Where post-training fits**

```mermaid
flowchart LR
  P[Pretraining on web data] --> M["Midtraining: mix instruction data into late pretraining"]
  M --> S["SFT: imitate demonstrations"]
  S --> R{Preference optimization}
  R -->|"PPO: reward model + on-policy rollouts"| F[Aligned chat model]
  R -->|"DPO: supervised loss on preference pairs"| F
  H[Pairwise preference data: humans or AI feedback] --> R
```

**PPO-based RLHF vs DPO**

```mermaid
flowchart TB
  subgraph PPO["RLHF with PPO"]
    direction LR
    p1[Preference pairs] --> p2[Train reward model]
    p2 --> p3["Policy samples rollouts"]
    p3 --> p4["Score with RM, minus KL to reference"]
    p4 --> p5["PPO update with value model"]
    p5 --> p3
  end
  subgraph DPO["DPO"]
    direction LR
    d1[Preference pairs] --> d2["One supervised loss: raise log-ratio of chosen, lower log-ratio of rejected"]
    d2 --> d3[Updated policy]
  end
```

## 1. Why post-training

- Pretraining gets you GPT-3. Getting to InstructGPT / ChatGPT needs **tighter control** over outputs — instruction following is a remarkable form of control.
- Pretraining data scales but isn't the behavior we want. So: collect data of the behaviors we *do* want and train on it. Three questions: what does that data look like, how do we use it best, and does it need scale?
- Caveat: public information is sparse. The best details come from the pre-ChatGPT era (Stiennon 2020 RLHF paper, Anthropic HH / Bai 2022). Today, open models rely heavily on distillation and closed labs treat data as secret sauce.
- Standard recipe (InstructGPT, Ouyang 2022): **imitation (SFT) → reinforcement (RLHF)**.

## 2. SFT data

**How open SFT datasets evolved:** FLAN → Self-Instruct → Alpaca → ShareGPT/Vicuna → OpenAssistant → WizardLM → Tulu 3 → Nemotron (tool use, agentic traces).

What varies across them:

- **"Chattiness"** — FLAN is valid NLP-benchmark data, but nobody wants to talk to a benchmark. Later datasets have longer, more detailed answers.
- **Detail and knowledge** — e.g. OpenAssistant answers include facts and citations. Can help or hurt (see below).
- **Tool use** — in the last year or two SFT has shifted heavily toward tool use and agentic workflows.
- Less visible but important: **scale** and **safety**.

**Style (length, bullet points)**

- Models vary a lot in response length depending on SFT data.
- **Preference evaluations are strongly biased toward longer answers** — for both human and GPT-4 judges.
- But style mostly doesn't move standard benchmark scores.

**Knowledge and hallucination**

- An SFT example with a citation teaches two things: the specific fact (that paper exists) and the behavior "output citations when asked". If the model didn't already know the fact, it learns to **make things up**.
- Folklore backed by evidence (Schulman 2023; Gekhman 2023): **fine-tuning on facts the model doesn't know increases hallucination**.
- Takeaways: avoid SFT on tail knowledge even if that's the use case; RL-style correctness feedback could help in principle; knowledge storage and extraction in LMs is messy.

**Safety**

- Deployed LMs need safety controls (misinformation, scams, spam).
- Public details are sparse; Llama 2 used on the order of a few thousand safety examples, mostly built from real user scenarios.
- **Small data goes a long way**: adding ~500 safety examples to Alpaca-style SFT makes models follow safety guidelines much better. The trade-off is over-refusal.

**SFT data takeaways**

1. SFT works best when it **extracts behaviors already learned in pretraining**, not when it adds new ones.
2. Adding even factually correct data can hurt (if the model didn't know it).
3. Small amounts of the right behavior (safety, instruction following, style) make a big difference, but there's a long tail that benefits from more data.

## 3. How to fine-tune: SFT → midtraining

- In academia SFT is just gradient descent on (prompt, response) pairs, loss on the response tokens.
- At scale, labs **turn instruction data into pretraining data** ("midtraining" / two-phase training):
  1. Pretrain on web data.
  2. Mix instruction-tuning data into the later part of pretraining (often during the LR decay phase).
  3. Do a short, real SFT round.
- This scales instruction tuning **without catastrophic forgetting**. Widely used but rarely documented; publicized by MiniCPM and JetMoE.

## 4. From imitation to optimization (RLHF)

- **SFT** fits p̂(y|x) ≈ p\*(y|x): pure generative modeling, needs samples from a reference "policy" (human demos).
- **RLHF** finds p̂ that maximizes E[R(y, x)] for a reward we can measure: the LM is now a **policy**, not a model of a distribution.
- **Why optimize? The generator–verifier (G-V) gap**: people are better at judging outputs than writing them. E.g. in news summarization, annotators often prefer model summaries over human-written reference summaries.

## 5. RLHF data

- Standard setup: **pairwise feedback** — show two responses, annotator picks the better one, following written guidelines (InstructGPT guidelines; Bard annotation docs leaked publicly).
- **Annotator workforce**: many platforms (Scale AI, Outlier…), large pay variation, and fast growth in **expert annotation**.
- **Crowdsourcing is hard**: hard to find high-quality annotators, hard to make them really check correctness, and they may use AI themselves. Also real **ethics** concerns about labor conditions.
- **Who annotates changes the model**: annotator demographics shift the model's opinions (Santurkar 2023); annotators' style preferences matter a lot (Hosking et al. 2024).
- **AI feedback**: GPT-4 pairwise judgments reach near-perfect system-level rank correlation with humans and agreement near human inter-annotator levels. Now standard in open models (UltraFeedback → Zephyr, Tulu 3, OLMo).
- **Self-training**: Constitutional AI (Bai et al.) — the model critiques and revises its own outputs against written principles.
- **Length bias** is one of the biggest side effects of RLHF: models get longer to win preferences (Singhal 2024; Chen 2024).

## 6. RLHF algorithms

**PPO (brief)** — policy gradient → TRPO → PPO with clipped ratios (covered in more depth in Lecture 16). The InstructGPT objective looks innocuous but PPO is **finicky** in practice.

**Ways people tried to avoid RL**: SFT with [GOOD]/[BAD] control tokens; train only on preferred outputs; train a reward model then SFT on its best samples; best-of-n (e.g. best of 1024).

**DPO (Direct Preference Optimization)** — "RLHF without tears":

- Removes the reward model and all on-policy machinery (rollouts, outer loops).
- Derivation:
  1. RLHF objective: max over π of E[r(x, y)] − β · KL(π ‖ π_ref).
  2. **Nonparametric assumption** (π can be any policy) → closed-form optimum: π\*(y|x) ∝ π_ref(y|x) · exp(r(x, y)/β).
  3. Solve for the **implied reward**: r(x, y) = β log[π(y|x)/π_ref(y|x)] + β log Z(x). (Same trick Kimi uses.)
  4. Plug into the Bradley–Terry preference model (Stiennon objective); Z(x) cancels:
     L_DPO = −log σ( β log[π(y_w|x)/π_ref(y_w|x)] − β log[π(y_l|x)/π_ref(y_l|x)] )
- Conceptually: **MLE on pairwise preferences**, with the reward parameterized by the policy itself.
- The gradient is "**push up the good response, push down the bad one**", weighted by how wrong the implied reward model currently is.
- Used in Llama 3 and many open models (DPO + expert iteration / rejection sampling).
- **Variants** (too many): two worth knowing from Tulu 3 — **SimPO** (no reference model) and **length-normalized DPO**.
- **PPO vs DPO**: PPO can still match or beat DPO. RL empirical results are highly contingent on setup details, so be skeptical of single comparisons.

## 7. Things to watch out for

- **Over-optimization**: optimizing a learned reward overfits past a point — true reward goes up, then down. Holds for human preferences and noisy LM preferences, but not for noiseless LM preferences — i.e. the noise/proxy is the problem. (This motivates RLVR in Lecture 16.)
- **Mode collapse / lost calibration**: after RLHF the model is no longer a calibrated probabilistic model — it becomes overconfident and less diverse.

## 8. Takeaways

1. SFT data: extract existing behaviors, don't inject new knowledge; small, targeted data (safety, style) goes a long way.
2. At scale, instruction data moves into pretraining (midtraining) to avoid forgetting.
3. RLHF data collection is hard — annotator quality, demographics, style and length biases all leak into the model; AI feedback is now standard.
4. PPO is complex; DPO is a simple supervised alternative derived from the same objective.
5. Watch for over-optimization and lost calibration.

## Interview angles

- *SFT vs RLHF?* SFT imitates demonstrations; RLHF optimizes a reward, exploiting the generator–verifier gap.
- *Why can SFT increase hallucination?* Training on facts the model doesn't know teaches it to produce confident-sounding unknown facts.
- *Derive DPO in 3 steps:* KL-regularized objective → closed-form optimal policy → implied reward plugged into Bradley–Terry (partition function cancels).
- *Main risks of RLHF?* Reward over-optimization, length bias, annotator bias, lost calibration.
- *How do you use LLM-as-judge safely?* Calibrate on a human gold set, check length and position bias — same issues as RLHF preference data (ties to the LLM-as-judge relevance-labeling system in the ads prep).
