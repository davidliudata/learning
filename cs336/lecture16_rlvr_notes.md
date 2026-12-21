# CS336 Lecture 16 — Post-training 2: RL from Verifiable Rewards (RLVR)

Source: [lecture_16.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf) (Tatsu Hashimoto, Spring 2026). Notes are a summary; equations are written out in standard form because most of the slides' math is in images.

Abbreviations (GRPO, KV, SFT, …) are spelled out in [GLOSSARY.md](GLOSSARY.md).

## Key figures

Diagrams below are my own sketches (Mermaid, renders on GitHub). For the original figures, see the slides: [lecture_16.pdf](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf).

| Slide page | Classic figure |
|---|---|
| p.9 | PPO for language models (token-level actions, end-of-sequence reward) |
| p.16 | Healthy PPO training curves |
| p.18 | PPO vs GRPO objective (DeepSeekMath) |
| p.21 | GRPO vs RFT results |
| p.23–24 | GRPO's biased baseline and length bias (Dr. GRPO) |
| p.29–30 | R1-Zero response length / "aha moment" and the Dr. GRPO rebuttal |
| p.31 | R1 pipeline |
| p.43 | Kimi length reward |
| p.46 | Kimi RL infrastructure |
| p.50 | Qwen 3 post-training stages |

**GRPO training loop**

```mermaid
flowchart LR
  A[Prompt batch] --> B["Sample G responses per prompt"]
  B --> C["Verifier reward: correct and format"]
  C --> D["Advantage = r minus group mean, divided by group std"]
  D --> E["Policy gradient step with clipping and KL"]
  E --> B
  D -. "Dr. GRPO: drop std, constant length normalizer" .-> E
```

**DeepSeek R1 pipeline**

```mermaid
flowchart LR
  V3[DeepSeek-V3 base] -->|GRPO, rule rewards only| Z[R1-Zero]
  V3 --> S1["Long-CoT cold-start SFT"]
  S1 --> RL["Reasoning RL with GRPO plus language-consistency reward"]
  RL --> S2["SFT: 600k reasoning + 200k general"]
  S2 --> RH["RLHF stage, also GRPO"]
  RH --> R1[DeepSeek-R1]
  R1 -->|800k CoT traces| D["Distilled Qwen 2.5 / Llama models"]
```

## 1. Why RLVR

- Pretraining + SFT + RLHF gets you to roughly GPT-3.5. Getting to o1 / R1-level reasoning needs **RL at scale**.
- RLHF can't be scaled cleanly: the reward model is a learned proxy, so pushing harder leads to **over-optimization** (reward hacking).
- Fix: move to domains where the reward is **exactly what you want and can be checked** — math answers, code that passes tests. Then you can optimize hard without the proxy breaking.

## 2. From PPO to GRPO

**Policy gradient → TRPO → PPO**

- Vanilla policy gradient: ∇θ E[R(z)] = E[R(z) ∇θ log pθ(z)]. Unbiased but **variance too high**.
- TRPO: linearize around the current policy with a trust region.
- PPO: simpler — **clip the probability ratio** at 1 ± ε (ε ≈ 0.2) so one update can't move the policy too far.

**PPO for language models in practice** (AlpacaFarm implementation)

- Each token is an action; a big reward arrives only at the end of the sequence — effectively a **bandit** problem.
- Reward shaping: per-token KL penalty against the reference model + full reward on the last token. In practice the KL term is clipped for stability.
- Advantages via GAE; since it's a bandit, γ = λ = 1 works (advantage = reward-to-go − value).
- Healthy training curves: total reward goes up, reward-model score goes up, KL reward goes negative.

**Why not PPO or DPO?**

- PPO: complicated to implement, needs a **value model** (memory-hungry, extra tuning).
- DPO: needs pairwise preference data, and is offline.

**GRPO (Group Relative Policy Optimization)**

- Start from PPO, **drop the value function**. For each prompt, sample a group of G responses and use the **z-score within the group** as the advantage:
  A_i = (r_i − mean(r_group)) / (std(r_group) + ε)
- Fully on-policy (one update per rollout batch) → it's just **policy gradient with group-normalized rewards**.
- Simple enough for tiny implementations (e.g. nano-aha-moment): compute rewards → normalize per group → KL term → gradient step.
- In DeepSeekMath, GRPO beat RFT (only reinforcing correct answers), with some extra gains from process supervision.

## 3. GRPO's flaws (and Dr. GRPO)

- **Baselines**: you can subtract any state-dependent term from the reward without biasing the gradient. Subtracting the group mean is a valid baseline.
- **Dividing by std is not a valid baseline** → the gradient becomes biased. Effect: it **upweights questions that are too easy or too hard** (low variance within the group).
- **Per-sequence length normalization** (1/|o_i|) adds a length bias. For wrong answers (negative advantage), longer responses get a smaller per-token penalty, so the model learns to **ramble when wrong**. This is one reason CoT length grows during training.
- **Dr. GRPO fix** (Liu et al. 2025): remove the std division and normalize by a **constant** instead of each sequence's length. This gets close to REINFORCE with a leave-one-out baseline.

> This maps directly onto Assignment 5: `advantage_normalizer` = std / none / mean (GRPO / Dr. GRPO / MaxRL) and `loss_normalization` = per-sequence vs constant.

## 4. Case studies

### DeepSeek R1

- Why it mattered: beat o1, **open and simple RL recipe**, and ended speculation that MCTS or process reward models (PRMs) were required.
- **R1-Zero** (controlled setting): GRPO directly on DeepSeek-V3 base, with only two rule-based rewards — **accuracy** (is the answer correct) and **format** (use thinking tags). A bit worse than o1.
  - Observed longer CoTs and an "aha moment" during training — but follow-up analysis (Dr. GRPO) suggests this is **overstated**: some of the length growth comes from the biased objective, and the base model already shows "aha" behavior.
- **Full R1 pipeline**: V3 → **reasoning SFT** (long-CoT cold-start data, for readability) → **RL with GRPO** (+ a language-consistency reward, since RL tends to mix languages in the CoT) → **SFT + RLHF** (600k reasoning samples judged by V3, 200k non-reasoning samples; GRPO also used for the RLHF stage).
- **Distillation**: 800k R1 CoT traces used to SFT Qwen 2.5 models — small models can learn to reason from traces. (Related: even ~1k high-quality math/science questions with long CoTs can bootstrap reasoning.)
- Listed as **unsuccessful**: PRMs and MCTS.

### Kimi K1.5

- Released at the same time as R1, also beat o1 with RL.
- **Data curation**: balance topics; exclude multiple-choice and true/false (too easy to guess right → false-positive rewards); keep only problems the model **fails at best-of-8**.
- **RL objective**: a DPO-style derivation with a squared loss as the surrogate → in effect a baselined policy gradient with regularization. No GRPO-style length bias.
- **Length control**: an extra length reward within each group, λ ∈ [−0.5, 0.5], longer responses get negative values. Correct answers are pushed to be short; wrong answers are pushed to be shorter than the middle of the group's range. Turned on only later in training because it hurts performance early.
- **Curriculum**: easy → hard, and sample problems in proportion to (1 − success rate) to avoid re-solving solved ones.
- **Rewards**: code — generate new test cases for problems with ground-truth solutions; math — train a CoT reward model (800k samples) to check answer equivalence.
- **RL infra is hard**: on-policy means slow inference rollouts, switching between training and inference frameworks, and long CoTs make batches very uneven.
- Ablation: compared with expert iteration — RL's **negative gradients** (learning from wrong answers too) matter.

### Qwen 3

- Overall order: **reasoning SFT → reasoning RL → general RLHF → distillation** into smaller models.
- Same playbook as above: filter by difficulty with best-of-n, drop problems solvable without CoT, drop near-duplicates of validation data, manually filter CoT quality (guessing vs real reasoning).
- **GRPO on only 3,995 examples** — RLVR can work with very little data.
- **Thinking-mode fusion**: mix thinking and non-thinking data with tags; stop thinking early with a special string → controllable test-time compute.
- General RLHF slightly lowers math/STEM scores.
- **Agentic RL (Qwen 3 Coder Next)**: mid-training on repo-level GitHub code (~600B tokens), PRs with retrieved repo context, and synthetic agent trajectories; separate expert models (web dev, UX, QA, SWE) distilled into one; ~800k automatically built SWE-bench-style environments for agent RL.

## 5. Takeaways

1. Over-optimizing a learned reward is the core problem with RLHF; **verifiable rewards in narrow domains** avoid it.
2. **GRPO is simple** (no value model) and is what made RLVR practical — but its std and length normalization add biases; Dr. GRPO removes them.
3. The working recipe (R1, Kimi, Qwen 3): **difficulty-filtered data → small long-CoT SFT → GRPO-style RL with rule-based rewards → general SFT/RLHF → distill**.
4. RL systems efficiency (rollouts, framework switching, uneven lengths) is a major engineering challenge.

## Interview angles

- *Why GRPO over PPO?* No value model → less memory, fewer hyperparameters; the group mean is a cheap baseline.
- *What's wrong with GRPO?* Std division biases toward too-easy / too-hard prompts; length normalization rewards long wrong answers.
- *Why is RLVR more scalable than RLHF?* The reward can't be gamed the way a reward model can (as long as the verifier is right — false positives like guessable multiple-choice still need filtering).
- *How would you pick RL training data?* Difficulty filtering with best-of-n, remove guessable formats, curriculum by success rate.
- *Link to your own work:* the same "verifier must not be gameable" idea as the CS329Z HW2 shortcut tests on campaign_agent.
