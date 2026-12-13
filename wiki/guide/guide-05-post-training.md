---
title: "Part 5 — Post-training: SFT, Preference Optimization, RL"
aliases: []
tags: [guide, alignment, post-training, rlhf]
related: ["[[dpo]]", "[[grpo]]", "[[ppo]]", "[[rlhf]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 5 — Post-training: SFT, Preference Optimization, RL

> **⏱ ~4 min read** · **Practice:** [Fine-Tuning and Alignment (33 Qs)](practice/practice-03-fine-tuning-alignment.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

A pretrained base model predicts web text. Post-training turns it into a helpful, honest, harmless assistant and, increasingly, a strong reasoner.

<a id="sec-5-1"></a>
## 5.1 The standard pipeline

1. **Supervised fine-tuning (SFT / instruction tuning)** on (prompt, ideal response) pairs. Loss is computed only on response tokens (prompt tokens masked). Uses a chat template with special role tokens.
2. **Preference optimization**: RLHF with PPO, or direct methods like DPO, on human or AI preference data.
3. **RL with verifiable rewards (RLVR)** for math, code and other checkable tasks, which is the main driver of "reasoning" models.
4. **Safety tuning, red-teaming, evaluation**, iterated.

**Data quality beats quantity in SFT.** LIMA showed ~1k carefully curated examples can teach format and style ("superficial alignment hypothesis": knowledge comes from pretraining; alignment teaches format). Synthetic data (Self-Instruct, Evol-Instruct, distillation from stronger models) is now standard.

<!-- crosslink:start -->
**Deep dives:** [[rlhf]]
<!-- crosslink:end -->

<a id="sec-5-2"></a>
## 5.2 RLHF (InstructGPT recipe)

1. **Collect comparisons**: for prompt $x$, humans rank responses $y_w \succ y_l$.
2. **Train a reward model** (an LM with a scalar head) with the **Bradley–Terry** loss:
   $$\mathcal{L}_{RM} = -\log \sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big)$$
3. **Optimize the policy with PPO** to maximize
   $$\mathbb{E}\big[r_\phi(x,y)\big] - \beta\, D_{KL}\big(\pi_\theta(\cdot|x)\,\|\,\pi_{ref}(\cdot|x)\big)$$
   The **KL penalty** keeps the policy near the SFT model, which prevents reward hacking and preserves fluency.

**PPO clipped objective**: with ratio $r_t = \pi_\theta(a_t|s_t)/\pi_{old}(a_t|s_t)$ and advantage $A_t$ (from GAE with a value/critic model),
$$\mathcal{L}^{CLIP} = \mathbb{E}\big[\min(r_t A_t,\ \text{clip}(r_t, 1-\epsilon, 1+\epsilon)A_t)\big]$$

**Cost**: four models in memory (policy, reference, reward, value/critic). Sensitive to hyperparameters.

**Reward hacking**: policy exploits RM flaws (verbosity, sycophancy, confident tone, formatting). Mitigations: KL penalty, RM ensembles, length normalization, fresh preference data, rule-based checks.

<!-- crosslink:start -->
**Deep dives:** [[ppo]] · [[rlhf]]
<!-- crosslink:end -->

<a id="sec-5-3"></a>
## 5.3 DPO and direct alignment

**DPO (Direct Preference Optimization)** shows the KL-regularized RLHF objective has a closed-form optimal policy, so the reward can be expressed through the policy itself. Train with a simple classification loss, no RM, no sampling:

$$\mathcal{L}_{DPO} = -\log\sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right]\right)$$

- **Pros**: simple, stable, two models (policy + frozen reference), cheap.
- **Cons**: offline (no exploration), can over-optimize, sometimes lowers likelihood of *both* chosen and rejected; quality depends heavily on preference-data distribution.
- **Relatives**: IPO (fixes overfitting to deterministic preferences), **KTO** (needs only thumbs-up/down, not pairs), **ORPO** (merges SFT and preference into one stage, no reference model), **SimPO** (length-normalized, reference-free), online/iterative DPO (re-sample pairs from the current policy).

<!-- crosslink:start -->
**Deep dives:** [[dpo]]
<!-- crosslink:end -->

<a id="sec-5-4"></a>
## 5.4 RL for reasoning: GRPO and RLVR

- **RLVR**: reward comes from a verifier (unit tests pass, math answer matches, format correct) instead of a learned RM. Much harder to hack.
- **GRPO (Group Relative Policy Optimization, DeepSeekMath / R1)**: for each prompt, sample a group of $G$ responses; advantage of each = $(r_i - \text{mean}(r))/\text{std}(r)$. **No critic/value model**, saving memory. Keeps PPO-style clipping and a KL term (some variants drop KL).
- **Variants**: DAPO, Dr. GRPO (fix length/normalization biases), RLOO (leave-one-out baseline).
- **Observed behaviors**: long chain-of-thought, self-verification and backtracking emerge; response length grows over training.
- **Outcome vs process reward models**: ORM scores the final answer; PRM scores each reasoning step (denser signal, expensive labels; used for search/reranking).

<!-- crosslink:start -->
**Deep dives:** [[grpo]]
<!-- crosslink:end -->

<a id="sec-5-5"></a>
## 5.5 RLAIF and Constitutional AI

- **RLAIF**: an AI model generates preference labels instead of humans.
- **Constitutional AI (Anthropic)**: (1) supervised phase where the model critiques and revises its own outputs against written principles; (2) RL phase using AI preference labels guided by the constitution. Scales harmlessness training with fewer human labels and makes the principles explicit.

<!-- crosslink:start -->
**Deep dives:** [[rlhf]]
<!-- crosslink:end -->

<a id="sec-5-6"></a>
## 5.6 Distillation

- **Logit (soft-label) distillation**: student minimizes KL to teacher's temperature-softened distribution; teacher's "dark knowledge" (relative probabilities of wrong answers) is informative.
- **Sequence-level distillation**: student is SFT'd on teacher-generated outputs (most common with API teachers).
- **On-policy distillation**: student generates, teacher scores/corrects; reduces exposure bias.
- Reasoning traces from large models distill effectively into small models.

<a id="sec-5-7"></a>
## 5.7 Interview angles

- *Why not just SFT on the best responses?* → SFT imitates; it cannot learn from what *not* to do. Preference methods use negative signal and can exceed the demonstrator.
- *Why the KL penalty?* → prevents reward hacking, mode collapse, and drift from the language prior.
- *DPO vs PPO?* → DPO: simple, offline, cheap. PPO/online RL: exploration, better ceiling, more engineering.
- *Why did GRPO become popular?* → no critic (memory), works with sparse verifiable rewards, simple group baseline.
- *What is sycophancy and where does it come from?* → agreeing with the user's stated views; human raters prefer agreeable answers, so RMs reward it.

---

[← Part 4](guide-04-pretraining.md) · [Guide Hub](index.md) · [Part 6 →](guide-06-peft.md)
