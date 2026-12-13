---
title: "Fine-Tuning & Alignment Q&A"
tags: [qa, fine-tuning, alignment, rlhf, dpo, grpo, lora]
related: ["[[lora-qlora]]", "[[rlhf]]", "[[dpo]]", "[[grpo]]", "[[ppo]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# Fine-Tuning & Alignment Q&A

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Section 20.3). For collapsible flashcards, see [[practice-03-fine-tuning-alignment]].

---

## L1 — Foundations & Recall

### Q7. What are adapter layers?

**A:** Insert small bottleneck MLP modules (down-project → nonlinearity → up-project, with a residual) inside each transformer layer and train only them. Parameter-efficient and modular, but unlike LoRA they add inference latency because they can't be merged into the weights.

---

### Q13. What is instruction tuning, and why do chat models need it?

**A:** SFT on diverse instruction–response pairs across many tasks (FLAN, Alpaca-style, curated or synthetic). It teaches a base model to follow instructions zero-shot, use the chat format, and behave as an assistant rather than continuing text.

---

### Q15. What is catastrophic forgetting, and how do you avoid it?

**A:** Losing general capabilities when fine-tuning on a narrow distribution. Prevent with LoRA/PEFT, low learning rate and few epochs, mixing in general instruction data (replay), regularization toward the base model, model merging, and regression evals on general benchmarks after each run. (see [[guide-06-peft#sec-6-5]])

---

### Q27. What is RL with verifiable rewards, and when does it beat a learned reward model?

**A:** RL with Verifiable Rewards: the reward comes from a programmatic check (unit tests pass, math answer matches, output parses, constraint satisfied). It beats learned reward models whenever correctness can be checked automatically, because it can't be flattered or gamed the way a reward model can, scales without human labels, and drives reasoning gains. It doesn't apply to subjective qualities like tone or helpfulness. (see [[guide-05-post-training#sec-5-4]])

---

---

## L2 — Applied & Mechanism

### Q1. When is fine-tuning the right tool?

**A:** Continuing training of a pretrained model on task- or domain-specific data to change its behavior. Fine-tune when prompting and RAG can't reach the bar on *behavior*: strict formats, consistent tone or style, a narrow task at lower latency/cost (distilling into a small model), specialized reasoning patterns, or domain language. Don't fine-tune to inject frequently changing facts; use RAG. (see [[guide-06-peft#sec-6-1]])

---

### Q2. Full fine-tuning vs parameter-efficient methods: what are the trade-offs?

**A:** Full fine-tuning updates all weights: highest ceiling but needs ~16 bytes/param of memory with Adam, a full model copy per task, and risks more forgetting. PEFT (LoRA, adapters, prompt tuning) trains a small set of extra parameters with the base frozen: far less memory, small swappable artifacts, many tasks per base model, usually close to full-FT quality.

---

### Q3. Explain how LoRA works.

**A:** Low-Rank Adaptation freezes W₀ and learns ΔW = (α/r)·BA, where B (d×r) and A (r×k) have small rank r. B starts at zero so training begins at the base model. Trainable parameters drop by 100–1000×, and BA can be merged into W₀ after training, so there's no inference overhead. (see [[guide-06-peft#sec-6-2]], [[guide-16-coding-drills#sec-16-9]])

---

### Q4. How does QLoRA make big-model fine-tuning fit on one GPU?

**A:** LoRA on top of a base model quantized to 4-bit NormalFloat (NF4), with double quantization of the scale constants and paged optimizers to absorb memory spikes. Gradients flow through the dequantized 4-bit weights into BF16 LoRA adapters. A 7B model fits in ~6–10 GB and a 65–70B model on a single 48–80 GB GPU. (see [[guide-06-peft#sec-6-3]])

---

### Q5. Walk through the mechanics of a fine-tuning run.

**A:** Prepare (input, target) examples in the model's chat format; tokenize; run forward passes; compute cross-entropy on target tokens only (prompt tokens masked); backpropagate; update weights (or adapter weights) with AdamW at a small learning rate with warmup and decay; evaluate on held-out data and task metrics; repeat for 1–3 epochs; save and deploy or merge adapters.

---

### Q6. How do prefix tuning and prompt tuning differ from LoRA?

**A:** *Prompt tuning* learns a few soft-token embeddings prepended at the input layer only. *Prefix tuning* learns key/value vectors prepended at every layer's attention. Both leave weights untouched and steer through attention; they're very parameter-efficient but usually weaker and less stable than LoRA, which directly modifies weight matrices. They also consume part of the context length.

---

### Q8. Contrast pretraining, supervised fine-tuning and preference optimization.

**A:** *Pre-training*: next-token prediction on trillions of tokens of raw text; learns language, knowledge and reasoning. *SFT*: training on curated (prompt, ideal response) pairs; learns instruction-following, format and the assistant role. *Preference optimization*: learns from comparisons of better vs worse responses (via reward model + RL, or directly with DPO), improving helpfulness, harmlessness and nuance beyond imitation. (see [[guide-05-post-training#sec-5-1]])

---

### Q9. How does RLHF align a model?

**A:** Humans compare model responses; a reward model learns to predict their preferences; the policy is then optimized with RL (usually PPO) to maximize the reward minus a KL penalty that keeps it close to the SFT model. It made models like InstructGPT and ChatGPT far more helpful and safer than SFT alone. (see [[guide-05-post-training#sec-5-2]])

---

### Q10. How is a reward model built and trained?

**A:** An LM (often initialized from the SFT model) with a scalar output head, scoring how good a response is for a prompt. Trained on human preference pairs with the Bradley–Terry loss −log σ(r(chosen) − r(rejected)). Key issues: annotator noise, length and style biases, and policies exploiting its blind spots.

---

### Q11. What did Deep RL from Human Preferences (2017) show?

**A:** Christiano et al. (2017, OpenAI and DeepMind). Instead of hand-writing reward functions, humans compared short video clips of agent behavior in Atari and MuJoCo; a reward model was learned from those comparisons and used to train the RL agent. With about an hour of human feedback it learned behaviors like a simulated backflip. The same recipe was later applied to summarization and then to InstructGPT.

---

### Q12. Why did many teams switch from PPO-based RLHF to DPO, and when is online RL still preferable?

**A:** DPO needs no reward model, no sampling during training and no value network; it is a stable supervised-style loss with two models instead of four, and far easier to tune. Online RL is still better when exploration matters: the model learns from its own current outputs, can exceed the preference data, and works with verifiable rewards (math, code, tool use). Frontier reasoning models rely on online RL (PPO/GRPO-style). Iterative/online DPO is a middle ground.

---

### Q14. How do you build a fine-tuning dataset?

**A:** Define the target behavior and success metrics; collect real examples (logs, expert-written), augmented with filtered synthetic data; clean (dedupe, fix errors, remove PII, balance classes and lengths); format into the exact chat template with roles; split train/validation/test with no leakage; and check quality by reading samples. A few thousand high-quality examples often beat a much larger noisy set.

---

### Q16. Prompting, RAG or fine-tuning: how do you decide?

**A:** Start with prompting (fast, cheap). Add RAG when the gap is knowledge: private, fresh or citable facts. Fine-tune when the gap is behavior, format, style, a narrow skill, or cost/latency (a small model replacing a big one) and you have good data. Combine them when needed. (see [[guide-06-peft#sec-6-1]])

---

### Q17. How do you judge whether a fine-tuned model is actually better?

**A:** Task metrics on a held-out test set that mirrors production (accuracy, F1, exact match, pass rate, or rubric scores via a validated LLM judge); side-by-side comparison with the base model and the prompted baseline; general-capability regression benchmarks; safety and refusal checks; format-compliance rate; and latency/cost. Loss alone isn't enough.

---

### Q18. How do you use synthetic data for fine-tuning without hurting quality?

**A:** Using LLMs to create training data: generating instructions (Self-Instruct, Evol-Instruct), answers from a stronger teacher, paraphrases, edge cases, or reasoning traces. Control quality with diverse seeds and personas, filtering (LLM judges, verifiers, dedup), human spot checks, and avoiding eval contamination. Check model licenses and provider terms before training on generated outputs.

---

### Q19. Which hyperparameters matter most when fine-tuning?

**A:** Learning rate (full FT ~1e-5–5e-5; LoRA ~1e-4–2e-4) with warmup and cosine/linear decay; epochs (1–3; more risks overfitting); effective batch size (via gradient accumulation); max sequence length and packing; LoRA rank r (8–64), alpha (≈ r or 2r), dropout and target modules (all linear layers usually best); weight decay; and for DPO, β (~0.1).

---

### Q20. Work out the GPU memory for a 7B model under full fine-tuning (bf16, Adam), LoRA and QLoRA.

**A:** *Full FT*: weights 2 B + grads 2 B + FP32 master 4 B + Adam m and v 8 B ≈ 16 B/param → 7B × 16 ≈ **112 GB** plus activations, so multiple 80 GB GPUs with ZeRO/FSDP or offload. *LoRA*: frozen BF16 weights 14 GB + adapters (~20–80M params with their grads and optimizer states, a few hundred MB to ~1 GB) + activations (reduced with gradient checkpointing) → roughly **18–30 GB**, fits a 24–40 GB GPU. *QLoRA*: 4-bit weights ≈ **3.5–4 GB** + adapters + activations → roughly **6–12 GB**, fits a consumer 12–16 GB card for modest sequence lengths.

---

### Q21. How would you adapt a model to a specialist domain such as law, medicine or finance?

**A:** Decide whether you need knowledge (continued pretraining on domain text, plus RAG) or behavior (SFT on domain tasks). Build data with domain experts, including terminology, formats and edge cases; check tokenizer coverage; mix in general data to avoid forgetting; evaluate with domain benchmarks and expert review; and add safety constraints, since these are high-stakes domains (disclaimers, refusal of out-of-scope advice, citations).

---

### Q22. When does continued pretraining make sense?

**A:** Continuing the next-token objective on a large unlabeled domain corpus (billions of tokens) before SFT. Use it when the domain has distinct vocabulary and knowledge poorly covered in pretraining (chemistry, legal, a non-English language, code in a niche language). Mix in general data and use a re-warmed but low learning rate to limit forgetting.

---

### Q23. How can several LoRA adapters be combined?

**A:** Options: serve them separately and switch per request (multi-LoRA serving); linearly combine the deltas (weighted sum of each BA); or use merging methods that resolve conflicts, such as TIES (trim small deltas, resolve sign conflicts) and DARE (randomly drop and rescale deltas), or SVD-based merging. Always evaluate the merged model on every source task, since interference is common. (see [[guide-06-peft#sec-6-6]])

---

### Q24. SFT vs alignment training: what does each teach?

**A:** SFT imitates demonstrations: it learns what to say from examples of good responses. Alignment training (RLHF, DPO, Constitutional AI, RL) optimizes against preferences or rewards, using signal about what's *better* and *worse*, so it can improve nuanced qualities such as helpfulness, honesty and harmlessness, and calibrated refusals that are hard to demonstrate directly.

---

### Q25. How does RLAIF differ from RLHF?

**A:** RL from AI Feedback: an AI model, guided by principles or rubrics, produces the preference labels instead of humans. It is cheaper, faster and more scalable, and labels are consistent, but it inherits the labeling model's biases and blind spots. Often combined with human feedback for calibration.

---

### Q26. How does Constitutional AI differ from standard RLHF?

**A:** Anthropic's method: (1) the model critiques and revises its own responses against a written set of principles (a constitution), and is fine-tuned on the revisions; (2) RL uses AI-generated preference labels judged against the constitution (RLAIF). Unlike classic RLHF, harmlessness feedback comes mostly from AI judgment guided by explicit, inspectable principles rather than large volumes of human harmlessness labels. (see [[guide-05-post-training#sec-5-5]])

---

### Q28. What should you check legally before distilling from another model?

**A:** Training a student on a teacher's outputs (or logits) to copy its capability more cheaply. Legal considerations: many commercial API terms prohibit using outputs to develop competing models; open-model licenses may restrict use, naming or user counts (e.g. Llama license terms), or require attribution; copyright and privacy of the prompts and source data; and disclosure obligations in regulated settings. Check licenses and get legal review before shipping a distilled model.

---

---

## L3 — Scenarios & System Design

### Q29. Scenario: a fine-tuned model states wrong facts because of bad training data. How do you fix it?

**A:** Audit the data: sample and review, find systematic errors (wrong labels, outdated facts, conflicting examples), use an LLM or expert pass to flag suspicious examples, and trace bad outputs back to similar training examples. Clean or relabel, dedupe, remove contradictions, retrain, and add a factuality eval. Move factual knowledge to RAG where possible.

---

### Q30. Scenario: you're building a domain assistant. How do you choose between LoRA and full fine-tuning?

**A:** Default to LoRA: cheaper, faster iteration, less forgetting, easy rollback, and multi-adapter serving. Choose full fine-tuning when you have a lot of data (hundreds of millions of tokens or more), a large distribution shift (new language, heavy domain knowledge), LoRA plateaus below the bar in experiments, and you can afford the compute and serving of a separate model. Run a small comparison on your eval set before committing.

---

### Q31. Scenario: the fine-tuned model reproduces training examples word for word. What do you change?

**A:** Fewer epochs and early stopping on validation loss; lower learning rate; deduplicate training data; more diverse data or augmentation (paraphrases); smaller LoRA rank, dropout or weight decay; and test for verbatim regurgitation with extraction probes.

---

### Q32. Scenario: after domain fine-tuning, the model lost general skills. How do you restore them?

**A:** Mix general instruction data into training (5–30% replay); use LoRA instead of full FT or a lower rank; reduce learning rate and epochs; merge the fine-tuned and base weights (interpolate); and track general benchmarks during training to pick a checkpoint that balances both.

---

### Q33. Scenario: annotators disagree a lot on preference labels. How do you raise data quality?

**A:** Diagnose: are guidelines ambiguous, tasks too subjective, or annotators poorly trained? Fix guidelines with clear rubrics and examples; train and calibrate annotators with gold questions; measure inter-annotator agreement (Cohen's/Fleiss' κ) per task type; collect multiple labels per item and aggregate; allow "tie" or "both bad"; drop or down-weight low-agreement items; and use expert annotators for specialized domains.

---
