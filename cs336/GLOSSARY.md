# CS336 Glossary — Abbreviations

Abbreviations used in the lecture notes, with the lecture(s) they appear in
(L3 architecture, L10 inference, L15 post-training, L16 RLVR).

## Architecture (L3)

| Abbr. | Full name | Lectures |
|---|---|---|
| FFN | Feed-Forward Network | L3 |
| MLP | Multi-Layer Perceptron | L3, L10 |
| LayerNorm | Layer Normalization | L3 |
| RMSNorm | Root Mean Square Normalization | L3 |
| QK-norm | Query-Key normalization (normalize queries and keys before attention) | L3 |
| ReLU | Rectified Linear Unit | L3 |
| GeLU | Gaussian Error Linear Unit | L3 |
| GLU | Gated Linear Unit | L3 |
| GeGLU | GeLU-Gated Linear Unit | L3 |
| SwiGLU | Swish-Gated Linear Unit | L3 |
| RoPE | Rotary Position Embedding | L3, L10 |
| NoPE | No Position Embedding | L3 |
| SWA | Sliding-Window Attention | L3 |
| SSM | State Space Model | L3 |
| LM / LLM | Language Model / Large Language Model | all |

## Attention and KV cache (L3, L10)

| Abbr. | Full name | Lectures |
|---|---|---|
| KV | Key-Value (as in KV cache) | L3, L10 |
| MHA | Multi-Head Attention | L3, L10 |
| MQA | Multi-Query Attention | L3, L10 |
| GQA | Grouped-Query Attention | L3, L10 |
| MLA | Multi-head Latent Attention | L3, L10 |
| CLA | Cross-Layer Attention | L10 |

## Inference and hardware (L10)

| Abbr. | Full name | Lectures |
|---|---|---|
| TTFT | Time To First Token | L10 |
| FLOPs | Floating-Point Operations | L3, L10 |
| TFLOP/s | Tera (10¹²) Floating-Point Operations per second | L10 |
| GB / TB | Gigabyte / Terabyte | L3, L10 |
| HBM | High-Bandwidth Memory (GPU main memory) | L10 |
| GPU / CPU | Graphics / Central Processing Unit | L10 |
| CUDA | Compute Unified Device Architecture (NVIDIA's GPU programming platform) | L10 |
| bf16 / fp16 | bfloat16 (brain floating point, 16-bit) / 16-bit floating point | L10 |
| QAT | Quantization-Aware Training | L10 |
| PTQ | Post-Training Quantization | L10 |
| GPTQ | GPT Quantization (post-training quantization using second-order info) | L10 |
| AWQ | Activation-aware Weight Quantization | L10 |
| EAGLE | Extrapolation Algorithm for Greater Language-model Efficiency (speculative decoding) | L10 |
| EOS | End Of Sequence (token) | L10 |
| OS | Operating System | L10 |
| JAX | Google's numerical computing library (autograd + XLA); not an acronym in practice | L10 |

## Post-training and RL (L15, L16)

| Abbr. | Full name | Lectures |
|---|---|---|
| SFT | Supervised Fine-Tuning | L15, L16 |
| RL | Reinforcement Learning | L10, L15, L16 |
| RLHF | Reinforcement Learning from Human Feedback | L15, L16 |
| RLVR | Reinforcement Learning from Verifiable Rewards | L15, L16 |
| RM | Reward Model | L15 |
| PRM | Process Reward Model | L16 |
| KL | Kullback–Leibler (divergence) | L15, L16 |
| MLE | Maximum Likelihood Estimation | L15 |
| PPO | Proximal Policy Optimization | L15, L16 |
| TRPO | Trust Region Policy Optimization | L15, L16 |
| GAE | Generalized Advantage Estimation | L16 |
| GRPO | Group Relative Policy Optimization | L10, L16 |
| DPO | Direct Preference Optimization | L15, L16 |
| SimPO | Simple Preference Optimization | L15 |
| RFT | Rejection Fine-Tuning, also called Expert Iteration (EI): SFT on the model's own correct rollouts | L16 |
| MaxRL | Maximum Likelihood RL (Tajwar et al., 2026): normalizes advantages by the group mean | L16 |
| Dr. GRPO | GRPO Done Right (no std normalization, constant length normalization) | L16 |
| REINFORCE | REward Increment = Nonnegative Factor × Offset Reinforcement × Characteristic Eligibility (Williams 1992) | L16 |
| CoT | Chain of Thought | L16 |
| MCTS | Monte Carlo Tree Search | L16 |
| LR | Learning Rate | all |
| QA | Question Answering | L16 |
| STEM | Science, Technology, Engineering, Mathematics | L16 |
| SWE | Software Engineering (as in SWE-bench) | L16 |
| PR | Pull Request | L16 |
| UX | User Experience | L16 |
| AI | Artificial Intelligence | L15 |
| NLP | Natural Language Processing | L15 |

## Models and datasets

| Abbr. | Full name | Lectures |
|---|---|---|
| GPT | Generative Pre-trained Transformer | all |
| BERT | Bidirectional Encoder Representations from Transformers | L3 |
| PaLM | Pathways Language Model | L3 |
| LLaMA | Large Language Model Meta AI | L3 |
| OLMo | Open Language Model (AI2) | L3, L15 |
| OPT | Open Pre-trained Transformer (Meta) | L3 |
| BLOOM | BigScience Large Open-science Open-access Multilingual Language Model | L3 |
| LaMDA | Language Model for Dialogue Applications | L3 |
| DCLM | DataComp for Language Models | L3 |
| FLAN | Fine-tuned LAnguage Net | L15 |
| HH | Helpful and Harmless (Anthropic preference dataset) | L15 |
| GSM8K | Grade School Math 8K (8.5k word problems; used in HW5) | HW5 |
