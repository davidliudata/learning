# A5 write-up (core scope)

## 1. Prompting baselines — OLMo-2-0425-1B on GSM8K (problem `prompting_baselines`)

Run: `scripts/eval_baseline.py` · n = 1024 test questions · temperature 1.0, top-p 1.0, max 512 tokens.

| Prompt | Accuracy | (1) format 1 / answer 1 | (2) format 1 / answer 0 | (3) format 0 / answer 0 | Mean tokens |
|---|---|---|---|---|---|
| question_only | | | | | |
| r1_zero (0-shot) | | | | | |
| r1_zero_three_shot | | | | | |

(a) Of ≥ 10 category-2 examples, how many are actually correct but mis-parsed? Same for category 3.

> _TODO_

(b) How does each prompt shape the model's behavior? (Does it just answer, ramble, continue the few-shot pattern…?)

> _TODO — paste 2–3 short examples_

## 2. Standard on-policy GRPO (problem `grpo_experiments_standard_on_policy`)

Run: `scripts/train_grpo.py`, handout hyperparameters, r1_zero prompt, seed 0 (1 seed instead of 4).
W&B run: _link_

| Metric | Start | End | Notes |
|---|---|---|---|
| val reward | | | |
| val format reward | | | |
| val response tokens | | | |
| train reward | | | |
| token entropy | | | |
| grad norm | | | |

Smoke run (10 steps) — evidence the script is correct:

> _TODO_

Rollouts before vs after training:

> _TODO_

Observations (≥ 25% final val accuracy?):

> _TODO_

## 3. Written problems (scheduled Wed 12/23)

- [ ] `baseline_calcs` — variance of the policy-gradient estimator with/without a baseline
- [ ] `think_about_length_normalization`
- [ ] `think_about_rft`
- [ ] `derive_difficulty_reweightings` (GRPO vs Dr. GRPO vs MaxRL)
- [ ] `think_about_advantage_normalization`
- [ ] `derive_surrogate_objectives` (importance reweighting)
- [ ] `think_about_importance_reweighting`

> _Answers go here._
