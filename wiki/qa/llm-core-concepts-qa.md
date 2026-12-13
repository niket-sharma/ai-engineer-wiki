---
title: "Core LLM Concepts Q&A"
tags: [qa, llm, transformers, architecture, attention]
related: ["[[transformer-architecture]]", "[[attention-mechanism]]", "[[positional-encoding]]", "[[flash-attention]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# Core LLM Concepts Q&A

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Section 20.1). For collapsible flashcards, see [[practice-01-core-llm]].

---

## L1 — Foundations & Recall

### Q5. Name the building blocks of a Transformer and what each one contributes.

**A:** Token embeddings; positional information (sinusoidal, learned, RoPE); multi-head self-attention; position-wise feed-forward network (MLP, now SwiGLU); residual connections; layer normalization (LayerNorm/RMSNorm); and an output projection + softmax over the vocabulary. Encoder–decoder models add cross-attention.

---

### Q11. What is an embedding, and where do embeddings show up in an LLM system?

**A:** Dense vectors representing discrete items (tokens, sentences, images) in a continuous space where geometric closeness reflects semantic similarity. Token embeddings are a learned lookup table inside the model; sentence embeddings come from encoders trained contrastively and power search and RAG. (see [[guide-03-tokenization-embeddings#sec-3-2]])

---

### Q18. What does the MLP block inside each Transformer layer do?

**A:** The per-token MLP in each block: expand d → ~4d (or 8/3·d with gating), apply a nonlinearity, project back. It holds about two-thirds of a dense model's parameters and is thought to store much of the factual knowledge (key–value memories). MoE models replace it with routed experts.

---

### Q19. What is a gated MLP such as SwiGLU, and why did it become standard?

**A:** A gated MLP: SwiGLU(x) = (SiLU(xW₁) ⊙ xW₃)W₂. The gate lets the network modulate information per dimension. Empirically it gives better quality than ReLU/GELU MLPs at the same compute, so Llama, Mistral, Qwen and others adopted it.

---

### Q27. What are logits, and which generation controls operate on them?

**A:** The raw, unnormalized scores the LM head outputs for each vocabulary token. Softmax turns them into probabilities. Generation manipulates logits before sampling: temperature scaling, top-k/top-p masking, repetition penalties, logit bias, and grammar masks for structured output.

---

### Q42. What does KL divergence measure, and where does it appear in LLM training?

**A:** D_KL(P‖Q) = Σ P log(P/Q): the expected extra information (nats/bits) needed when using Q to encode samples from P. Always ≥ 0, zero only if P = Q, and not symmetric. Used in distillation, as the RLHF penalty keeping the policy near the reference model, and in VAEs.

---

### Q43. What does a perplexity number tell you, and when is it misleading?

**A:** exp(average negative log-likelihood per token). It is the model's effective branching factor: perplexity 10 means as uncertain as picking uniformly among 10 tokens. Lower is better; it is only comparable across models with the same tokenizer and test data, and correlates loosely with downstream usefulness.

---

### Q46. What are attention sinks, and why do streaming models keep them?

**A:** Models dump a lot of attention onto the first few tokens (often BOS), which act as a "no-op" place for softmax mass to go when nothing is relevant. If a sliding-window cache evicts those tokens, quality collapses. StreamingLLM keeps the first few sink tokens plus a recent window, allowing stable generation over effectively unbounded streams.

---

### Q48. What does LayerNorm compute, and why not BatchNorm?

**A:** For each token vector, subtract the mean and divide by the standard deviation across features, then apply learned scale γ and shift β. Unlike BatchNorm it doesn't depend on batch statistics, so it works for variable-length sequences and batch size 1.

---

### Q70. What are small language models good for, and how are they built?

**A:** Models of roughly 0.5–10B parameters (Phi, Gemma, Llama 3.2 1B/3B, Qwen small, SmolLM) built for low latency, low cost, on-device and edge use. They rely on high-quality and synthetic data, heavy over-training and distillation from larger models. Great for narrow fine-tuned tasks, routing and classification; weaker on broad knowledge and complex reasoning.

---

### Q72. What is a System One decision model such as Jev?

**A:** Per the Outcome School write-up: a "System One Model" returns a *decision* instead of text. Jev, announced by TypeSafe AI in September 2026, takes a state (text, list of texts or JSON) and a set of questions with fixed allowed answers, and returns typed answers (a choice, a score in a range, or yes/no) with calibrated probabilities, all in one parallel pass (reported ~70–500 ms). It is trained for calibration (rewarding probabilities that match outcomes) and cannot generate free text or explain itself. Think of it as a fast, calibrated classifier/decision layer next to LLMs. Verify details from the vendor before relying on them.

---

### Q73. What does it mean for a model to be autoregressive?

**A:** Models that factor the joint probability as a product of conditionals, p(x) = Π p(xₜ | x₍<ₜ₎), and generate one element at a time conditioned on everything generated so far. GPT-style LLMs are autoregressive; generation is sequential, which is why decoding latency matters.

---

### Q78. What is a recursive language model, and what problem does it solve?

**A:** An inference pattern where the full input lives in an external environment (e.g. a Python variable) rather than the prompt. The model writes code to inspect and split it and calls itself or other models on the pieces, possibly recursively, then combines the short results. It handles inputs far beyond the context window and avoids context rot, at the cost of many calls, latency and harder debugging.

---

### Q80. What is recursive self-improvement, and why do safety researchers watch it?

**A:** A system improving its own ability to improve: e.g. an AI that does AI research, producing better successors that do even better research. It could produce rapid capability growth, which is why it's central to AI safety discussions. Today's partial forms include models generating training data, writing training code, and agents that optimize their own prompts or scaffolds.

---

---

## L2 — Applied & Mechanism

### Q1. How did foundation models change the day-to-day job of an AI engineer?

**A:** Large models pretrained on broad data with self-supervision, then adapted to many tasks (GPT, Claude, Llama, CLIP). They shifted the work from training a model per task to *adapting* one model through prompting, RAG, tool use and light fine-tuning. The engineering focus moved to data and context, evaluation, latency, cost and safety rather than model architecture.

---

### Q2. Explain to a new teammate what an LLM is and how it produces text.

**A:** A transformer, usually decoder-only, with billions of parameters, trained to predict the next token on trillions of tokens. At inference it turns text into tokens, runs them through stacked attention + MLP layers to get a probability distribution over the vocabulary, samples a token, appends it, and repeats. Post-training (SFT, RLHF/DPO, RL on verifiable tasks) turns the raw predictor into a helpful assistant. (see [[guide-02-transformers]], [[guide-05-post-training]])

---

### Q3. Trace a chat request from the moment the user presses Send to the last streamed token.

**A:** The app sends the conversation to an API gateway (auth, rate limits, safety checks). The server applies the chat template (system prompt + history + tool definitions), tokenizes, and queues the request on an inference server. A continuous-batching engine runs **prefill** over the whole prompt (building the KV cache), then **decode** loops one token at a time with sampling, streaming tokens back over SSE. Tool calls (search, code) pause generation, run, and append results. Output passes moderation, then is detokenized and rendered.

---

### Q4. Why did the Transformer replace RNNs, and what is its basic idea?

**A:** A neural architecture (Vaswani et al., 2017) built from self-attention and feed-forward layers with residual connections and normalization. Attention lets every token gather information from every other token in parallel, which removed RNN-style sequential processing and made training scale. (see [[guide-02-transformers#sec-2-1]])

---

### Q6. Walk through a single forward pass of a decoder-only model, tensor shapes included.

**A:** (1) Token IDs → embedding lookup, shape (B, T, d). (2) For each of L blocks: RMSNorm → compute Q, K, V; apply RoPE to Q, K → causal attention softmax(QKᵀ/√d)V per head → concat → output projection → add residual; RMSNorm → SwiGLU MLP → add residual. (3) Final norm. (4) LM head projects to logits (B, T, V). (5) Training: cross-entropy against the next tokens. Inference: take the last position's logits, sample, append, repeat using the KV cache.

---

### Q7. Why do LLMs operate on tokens instead of characters or words?

**A:** Splitting text into units (tokens) from a fixed vocabulary, typically subwords, and mapping them to integer IDs. It balances vocabulary size against sequence length and determines cost, context usage, and failure modes (arithmetic, spelling, non-English inefficiency). (see [[guide-03-tokenization-embeddings#sec-3-1]])

---

### Q8. How is a BPE vocabulary learned, and how is new text encoded with it?

**A:** Start with characters (or bytes) as the vocabulary. Count adjacent symbol pairs across the corpus, merge the most frequent pair into a new symbol, and repeat until the target vocabulary size. Encoding applies the learned merges in order. Byte-level BPE (GPT family) guarantees no unknown tokens. (see [[guide-16-coding-drills#sec-16-8]])

---

### Q9. How do WordPiece and SentencePiece differ from plain BPE?

**A:** *WordPiece* (BERT) is like BPE but merges the pair that most increases corpus likelihood, scoring pairs by f(ab)/(f(a)f(b)); continuation pieces are marked with `##`. *SentencePiece* is a library that treats input as a raw character stream with spaces encoded as `▁`, so it is language-agnostic (no pre-tokenization); it implements BPE or the Unigram LM algorithm (start big, prune tokens that least reduce likelihood).

---

### Q10. Self-attention has no notion of order. How do Transformers recover it?

**A:** Self-attention is permutation-invariant: shuffling tokens gives the same set of outputs. Positional encoding injects order, either by adding position vectors to embeddings (sinusoidal or learned) or by modifying attention (RoPE rotates Q/K; ALiBi adds a distance penalty). (see [[guide-02-transformers#sec-2-4]])

---

### Q12. Describe the roles of queries, keys and values, using an analogy.

**A:** Each token is projected three ways. The **query** says what this token is looking for, the **key** says what each token offers for matching, and the **value** is the content it passes on. Scores = q·k (scaled), softmax turns them into weights, and the output is the weighted sum of values, like a soft, differentiable dictionary lookup.

---

### Q13. How does self-attention compute a token's new representation?

**A:** Attention where Q, K and V all come from the same sequence, so every token attends to the others (or earlier ones, with a causal mask). Output = softmax(QKᵀ/√dₖ + mask)V. It builds contextual representations: "bank" gets different vectors near "river" vs "loan". Cost is O(n²) in sequence length.

---

### Q14. Where is cross-attention used, and how does it differ from self-attention?

**A:** Attention where queries come from one sequence and keys/values from another, e.g. the decoder attending to encoder outputs in translation, or text tokens attending to image features in some vision-language models.

---

### Q15. What goes wrong if you drop the 1/√dₖ factor in attention?

**A:** If q and k components have unit variance, q·k has variance dₖ. Large scores push softmax into saturation (near one-hot), where gradients vanish. Dividing by √dₖ restores unit variance and keeps training stable.

---

### Q16. How does a causal mask enforce left-to-right prediction during training?

**A:** Setting attention scores for future positions to −∞ before softmax (an upper-triangular mask), so token *t* only sees tokens ≤ *t*. It makes next-token training valid in parallel and matches how generation works.

---

### Q17. What do we gain by splitting attention into many heads?

**A:** Split the model dimension into *h* heads, run attention independently in each lower-dimensional subspace, concatenate, and project. Heads can specialize (syntax, coreference, position, copying/induction) at roughly the same cost as one big head. (see [[guide-02-transformers#sec-2-2]])

---

### Q20. How would you define generative AI, and which model families fall under it?

**A:** Models that create new content (text, images, audio, video, code) by learning the data distribution, rather than only classifying or predicting labels. Main families: autoregressive transformers (LLMs), diffusion models (images, video), and older GANs/VAEs.

---

### Q21. What limits how much an LLM can read at once, and why should engineers care?

**A:** The maximum number of tokens (prompt + output) the model can attend to at once, e.g. 128k–1M+. It caps how much instruction, history, documents and tool output fit, drives cost and latency, and determines whether you need RAG, summarization or compaction.

---

### Q22. Why can't we just give models unlimited context?

**A:** Attention compute grows O(n²) and the KV cache grows linearly with length, so memory and latency rise fast. Models also only generalize reliably to lengths seen in training (position encodings extrapolate poorly), and long-range quality degrades ("lost in the middle", context rot).

---

### Q23. How does the temperature setting change a model's outputs?

**A:** Logits are divided by T before softmax. T < 1 sharpens the distribution (more deterministic); T > 1 flattens it (more diverse, more errors); T → 0 is greedy. Use low T for extraction, classification and code; moderate T for creative writing.

---

### Q24. Why does the first token take longer to appear than the ones after it?

**A:** The first token requires **prefill**: processing the entire prompt to build the KV cache, which is compute-heavy and scales with prompt length. Queueing and scheduling delays also land on it. After that, each decode step only processes one new token. That's why TTFT is reported separately from per-token latency.

---

### Q25. Contrast top-k and nucleus (top-p) sampling.

**A:** Top-k keeps the k most likely tokens and renormalizes. Top-p keeps the smallest set whose cumulative probability ≥ p. Top-k uses a fixed count regardless of the distribution's shape (too many options when confident, too few when uncertain); top-p adapts to the shape. (see [[guide-07-inference-serving#sec-7-1]], [[guide-16-coding-drills#sec-16-6]])

---

### Q26. Compare the common decoding strategies and give a failure mode for each.

**A:** *Greedy*: deterministic, fails with repetition loops and bland text. *Beam*: finds high-likelihood sequences, good for translation, but gives generic, repetitive output in open-ended chat. *Top-k*: fails when k mismatches the distribution's spread. *Top-p*: robust default, but with high temperature the tail can still produce nonsense. *Temperature*: too high gives incoherence, too low gives repetition. Min-p and repetition penalties patch some failures.

---

### Q28. How does a model decide it has finished its answer?

**A:** Special vocabulary tokens (e.g. `<|eot_id|>`, `</s>`) that mark the end of a turn. During post-training the model learns to emit them when its answer is complete. Generation also stops on max-token limits or client-specified stop sequences.

---

### Q29. A stop token and a stop sequence both end generation. How are they different?

**A:** A stop token is a single vocabulary ID the model itself generates; the engine stops when it is sampled. A stop sequence is an arbitrary string (e.g. `"\nUser:"`) that the serving layer watches for in the decoded text; it may span several tokens, and the matched text is usually trimmed from the output.

---

### Q30. Why are residual connections essential in deep Transformers?

**A:** Each sublayer's output is added to its input: x + f(x). This gives gradients a direct path through deep stacks, lets layers learn small refinements, and creates the "residual stream" that all layers read from and write to.

---

### Q31. When would you pick an open-weights model over a closed API, and vice versa?

**A:** *Open weights* (Llama, Qwen, Mistral, DeepSeek): data control, on-prem/air-gapped deployment, fine-tuning freedom, predictable cost at high volume, no vendor lock-in; but you own serving, scaling and safety. *Closed APIs*: usually frontier quality, zero infrastructure, fast iteration; but per-token costs, data-sharing and residency concerns, rate limits and version churn. Many teams use APIs to prototype and open models for high-volume or sensitive workloads.

---

### Q32. Compare encoder-only, decoder-only and encoder–decoder models and their typical uses.

**A:** Encoder-only (BERT): bidirectional attention, masked-LM training, best for classification, NER and embeddings. Decoder-only (GPT, Llama, Claude): causal attention, next-token training, best for generation and general-purpose assistants. Encoder–decoder (T5, BART): encoder reads input bidirectionally, decoder generates with cross-attention; strong for translation and summarization. (see [[guide-02-transformers#sec-2-5]])

---

### Q33. Explain the KV cache and why decoding would be slow without it.

**A:** During decoding, keys and values for past tokens don't change, so they are stored rather than recomputed. Each new token computes only its own Q, K, V and attends to the cache, cutting per-step work from re-processing the full sequence to O(n). Trade-off: the cache consumes a lot of GPU memory. (see [[guide-07-inference-serving#sec-7-3]])

---

### Q34. Size the KV cache for a 70B-class model and explain how it caps batch size and context.

**A:** Bytes = 2 × layers × KV heads × head_dim × seq_len × batch × bytes/element. Llama-3-70B (80 layers, 8 KV heads via GQA, dim 128, FP16): 2·80·8·128·2 ≈ 0.33 MB/token. 32 users × 8k tokens = 256k tokens ≈ 84 GB, more than many GPUs have after weights. Since memory left after weights is fixed, batch × context is capped: double the context, halve the batch. That's why GQA, KV quantization and paging matter.

---

### Q35. What techniques shrink the KV cache, and what do they trade away?

**A:** Techniques that shrink the cache: architectural (MQA/GQA share KV heads; DeepSeek's MLA caches a compressed latent), quantization (FP8/INT4 KV), eviction (keep only important tokens, e.g. H2O; StreamingLLM keeps attention sinks + a recent window), sliding-window layers, and cross-layer sharing. Each trades some quality on long-range recall for memory.

---

### Q36. How is distillation used to make LLMs cheaper?

**A:** Training a smaller student to imitate a larger teacher, via soft logits (KL to temperature-scaled teacher distribution) or, more commonly with LLMs, SFT on teacher-generated outputs (including reasoning traces). It yields cheaper, faster models that keep much of the teacher's quality on target tasks. (see [[guide-05-post-training#sec-5-6]])

---

### Q37. How does a Mixture-of-Experts layer route tokens? Use Mixtral as the example.

**A:** The dense MLP is replaced by several expert MLPs plus a router. Each token is sent to its top-k experts (Mixtral: 8 experts, top-2), and their outputs are combined using router weights. Mixtral 8×7B has ~47B total parameters but ~13B active per token, so it has the knowledge capacity of a large model at the compute cost of a smaller one. (see [[guide-02-transformers#sec-2-6]])

---

### Q38. Dense vs sparse models: what changes for compute, memory and serving?

**A:** Dense models use all parameters for every token. Sparse (MoE) models activate only a subset per token. Sparse models get more capacity per FLOP but need memory for all parameters, have load-balancing and communication challenges, and are harder to fine-tune and serve.

---

### Q39. Summarize the main architectural ideas in DeepSeek-V4.

**A:** Per the Outcome School summary: it is a family of open MoE models (V4-Flash ~284B total / 13B active; V4-Pro ~1.6T total / 49B active) with 1M-token context. Key ideas: a hybrid compressed attention that alternates layers which compress every 4 tokens and select top-k entries with a lightweight indexer, and layers that compress every 128 tokens with dense attention, cutting KV cache and per-token compute at long context; widened, stabilized residual streams (mHC); the Muon optimizer for most weights; FP4 quantization-aware training for experts; and post-training that merges SFT/GRPO domain specialists through on-policy distillation. Check the technical report for exact figures.

---

### Q40. How does FlashAttention speed up attention without approximating it?

**A:** An exact attention algorithm that is IO-aware: it tiles Q, K, V into fast on-chip SRAM and uses an online softmax (running max and sum) so the n×n score matrix is never written to slow HBM. Memory drops from O(n²) to O(n) and wall-clock time falls 2–4×, because attention is memory-bandwidth bound. (see [[guide-02-transformers#sec-2-7]])

---

### Q41. Why is cross-entropy the training loss for language models?

**A:** −Σ yᵢ log pᵢ: the negative log-probability the model assigns to the correct class or token. For LMs it's the average negative log-likelihood of each next token. Minimizing it equals minimizing KL divergence from the data distribution to the model.

---

### Q44. How does grouped-query attention cut memory compared with standard multi-head attention?

**A:** In MHA each query head has its own K and V heads. In GQA, groups of query heads share one K/V head (e.g. 64 query heads, 8 KV heads). The KV cache shrinks by the group factor (8× here) with little quality loss; MQA is the extreme with a single KV head. (see [[guide-02-transformers#sec-2-2]])

---

### Q45. How does sliding-window attention still let long-range information flow?

**A:** Each token attends only to the previous *w* tokens instead of the whole history, making cost O(n·w) and the KV cache bounded (a rolling buffer). Information still flows further because stacking L layers gives a receptive field of about L·w. Used in Mistral 7B and in alternating layers of models like Gemma.

---

### Q47. Explain rotary position embeddings and why they beat learned absolute positions.

**A:** RoPE rotates each pair of Q and K dimensions by an angle proportional to position (frequencies θᵢ = base^(−2i/d)). The dot product of a rotated q at position m and k at position n depends only on (m − n), giving relative position for free. It adds no parameters, works with linear-attention variants, and can be extended to longer contexts with interpolation (PI, NTK scaling, YaRN); learned absolute embeddings can't represent unseen positions. (see [[guide-02-transformers#sec-2-4]], [[guide-16-coding-drills#sec-16-5]])

---

### Q49. How does RMSNorm simplify LayerNorm?

**A:** x / √(mean(x²) + ε) · γ, so LayerNorm without mean subtraction or bias. Cheaper and empirically as good, so most modern LLMs (Llama, Mistral) use it.

---

### Q50. Why did Transformers move from Post-Norm to Pre-Norm?

**A:** Post-Norm normalizes after the residual add, so gradients pass through every normalization and deep models become unstable without careful warmup. Pre-Norm normalizes the sublayer input and leaves the residual path untouched, giving a clean gradient highway and stable training at depth. A final norm is added before the LM head.

---

### Q51. What did the Chinchilla scaling results change about model size versus training data?

**A:** Loss falls as a power law in parameters N, data D and compute C (≈ 6ND FLOPs). Chinchilla found compute-optimal training uses roughly 20 tokens per parameter, so many earlier models were under-trained. In practice teams over-train smaller models far beyond 20 tokens/param because inference cost scales with model size. (see [[guide-04-pretraining#sec-4-3]])

---

### Q69. Can a Transformer process images? Explain how.

**A:** Yes. Vision Transformers split an image into patches (e.g. 16×16 pixels), linearly embed each patch as a token, add position embeddings, and run a standard transformer. Vision-language models connect an image encoder to an LLM through a projector so image patches become tokens the LLM attends to. (see [[guide-14-reasoning-multimodal#sec-14-2]])

---

### Q71. What makes a reasoning model different from a standard chat model?

**A:** Models (OpenAI o-series, DeepSeek-R1, Claude extended thinking, Gemini thinking) that generate a long internal chain of thought before answering, trading test-time compute for accuracy on math, code, science and planning. Trained mainly with RL on verifiable rewards. Costlier and slower; can overthink easy problems. (see [[guide-14-reasoning-multimodal#sec-14-1]])

---

### Q74. Causal language modeling vs masked language modeling: what's the difference?

**A:** Autoregressive (causal) LM predicts the next token from left context only; natural for generation. Masked LM (BERT) hides ~15% of tokens and predicts them from both sides; gives strong bidirectional representations for understanding tasks but isn't a natural generator. Only masked positions give a training signal, versus every token in causal LM.

---

### Q75. Explain PPO and its role in RLHF.

**A:** A policy-gradient RL algorithm that limits how far each update moves the policy by clipping the probability ratio π_new/π_old to [1−ε, 1+ε], using advantages from a learned value function (GAE). In RLHF it maximizes reward-model score minus a KL penalty to the reference model. Needs policy, reference, reward and value models in memory. (see [[guide-05-post-training#sec-5-2]])

---

### Q76. Explain DPO and why it needs no reward model.

**A:** Optimizes preferences directly without a reward model or RL sampling. Using the closed-form solution of the KL-constrained RLHF objective, it trains with a logistic loss that raises the policy/reference log-ratio for chosen responses relative to rejected ones. Simple and stable, but offline. (see [[guide-05-post-training#sec-5-3]], [[guide-16-coding-drills#sec-16-10]])

---

### Q77. Explain GRPO and what it removes from PPO.

**A:** PPO variant from DeepSeekMath that drops the value model. For each prompt it samples a group of responses, scores them (often with a verifier), and uses each response's reward normalized by the group mean and std as its advantage. Less memory, works well with sparse verifiable rewards; core of DeepSeek-R1's reasoning training. (see [[guide-05-post-training#sec-5-4]])

---

### Q79. How can an LLM keep learning new things without forgetting old ones?

**A:** Updating a model with new knowledge or skills over time without catastrophic forgetting. Approaches: replay of old data, regularization (EWC, KL to the previous model), parameter isolation (new adapters per task), model merging, and, most commonly in practice, keeping knowledge outside the weights (RAG, memory, tools) so the model needn't be retrained.

---

### Q81. How do diffusion language models generate text without going left to right?

**A:** Instead of left-to-right generation, they start from a sequence of fully masked (noised) tokens and iteratively denoise: a bidirectional transformer predicts many tokens in parallel at each step, the most confident are kept, and the rest are re-masked and refined (e.g. LLaDA, Mercury, Gemini Diffusion). Benefits: parallel decoding (fast), global editing, infilling. Challenges: fixed or variable output length, no standard KV cache, and quality gaps on reasoning versus autoregressive models.

---

### Q82. How can you watermark LLM-generated text and detect it later?

**A:** A common scheme (Kirchenbauer et al.): at each step, hash the previous token to seed a pseudo-random split of the vocabulary into "green" and "red" lists, and add a small bias δ to green logits. Text then contains statistically too many green tokens; a detector with the key computes a z-score. Google's SynthID-Text uses tournament sampling for the same effect. Weaknesses: paraphrasing, translation, short texts and low-entropy outputs weaken detection.

---

### Q83. Compare RNNs and Transformers on training, inference and long-range memory.

**A:** RNNs process tokens sequentially with a hidden state: O(n) inference with constant memory, but no parallel training across time and difficulty with long-range dependencies (vanishing gradients). Transformers attend to all positions in parallel: excellent long-range modeling and parallel training, but O(n²) attention and a KV cache that grows with length. Modern SSMs (Mamba) and linear-attention models try to combine RNN-like inference with transformer-like training.

---

---

## L3 — Scenarios & System Design

### Q52. Scenario: the model keeps breaking your required output format. What do you do?

**A:** Use the provider's structured-output / JSON-schema mode or constrained decoding (grammar masks) to guarantee validity. Put the schema and one or two examples in the prompt, keep instructions near the end, lower temperature, and prefill the opening brace where supported. Validate with Pydantic and retry with the error message. If it still fails at scale, fine-tune on correctly formatted examples.

---

### Q53. Scenario: documents are too long for the context window. What are your options?

**A:** Retrieve only relevant chunks (RAG) instead of sending everything; map-reduce or refine summarization over chunks; hierarchical summaries; compress with an extraction pass; use a longer-context model if cost allows; or use agentic search (let the model navigate sections). Measure answer quality against a full-context baseline on a sample.

---

### Q54. Scenario: the model invents answers instead of admitting uncertainty. How do you fix that?

**A:** Explicitly allow and reward abstention in the prompt ("If the answer isn't in the documents, say you don't know"); ground with RAG and require citations; add a retrieval-score or answerability check before generation; use self-consistency (disagreement across samples signals uncertainty); and include unanswerable examples in evals and fine-tuning data.

---

### Q55. Scenario: answers are far longer than users want. How do you rein them in?

**A:** Specify length concretely ("≤ 3 sentences", "under 100 words") and show a short example; set max_tokens as a hard cap; ask for a specific structure; tell it to skip preambles and recaps; and for persistent issues, fine-tune or DPO on concise responses. Note that RLHF reward models often reward length, which is part of the cause.

---

### Q56. Scenario: a model regurgitates confidential text it was trained on. How do you stop it?

**A:** Remove or dedupe sensitive data before training (duplicates drive memorization); scrub PII and secrets; train with differential privacy if necessary; add output filters that detect verbatim leakage (n-gram matching against the sensitive corpus, PII/secret scanners); and test with extraction attacks. If already leaked in deployed weights, retrain or fine-tune with unlearning methods and roll back the model.

---

### Q57. Scenario: a coding assistant keeps suggesting deprecated APIs. What's the fix?

**A:** Ground it with current documentation via RAG (version-specific docs, changelogs); pass the project's dependency versions in context; add linters, type checkers and tests that run on generated code and feed errors back; give tools to look up docs; and fine-tune on recent code if you control the model.

---

### Q58. Scenario: critical domain terms get chopped into odd subword pieces. What can you do?

**A:** Measure the impact first: often the model handles split terms fine. If not: add domain tokens to the vocabulary and resize embeddings (initialize new embeddings as the mean of their subword pieces), then continue pretraining on domain text so they're learned; or train a domain tokenizer for a from-scratch model. For retrieval, use hybrid search so exact terms still match.

---

### Q59. Scenario: long generations exhaust GPU memory through the KV cache. How do you cope?

**A:** GQA/MQA models; KV quantization (FP8/INT4); PagedAttention to avoid fragmentation; sliding windows with attention sinks; eviction policies (H2O, SnapKV); offloading cold KV to CPU memory; prefix sharing across requests; and limiting max context or batch size per replica.

---

### Q60. Scenario: training on long documents runs out of memory. How do you scale attention?

**A:** FlashAttention first (memory becomes linear). Then gradient checkpointing for training, sliding-window or sparse attention, context parallelism / ring attention across GPUs, RoPE scaling plus long-context fine-tuning, or architectural hybrids (SSM layers such as Mamba). Or avoid the long context entirely with retrieval or chunked processing.

---

### Q61. Scenario: the distilled small model can't match the teacher on multi-step reasoning. What next?

**A:** Distill reasoning traces (chain of thought), not just final answers; increase coverage of hard examples and filter teacher outputs for correctness; use on-policy distillation (student generates, teacher scores or corrects); add RL with verifiable rewards on the student; or pick a larger student. Some capability gaps are capacity-bound.

---

### Q62. Scenario: alignment training made the model safer but weaker on hard tasks. How do you recover capability?

**A:** Mix capability data (math, code, reasoning) into preference and RL training; tune the KL coefficient so the policy doesn't drift too far; make safety data precise (refuse what's actually harmful, help with borderline-but-fine requests) to reduce over-refusal; use separate safety classifiers rather than baking everything into the model; and track capability benchmarks alongside safety metrics at every checkpoint.

---

### Q63. Scenario: the policy learned to score high on the reward model without getting better. What do you do?

**A:** Find the exploit by reading high-reward samples (often length, flattery, formatting). Then: strengthen the KL penalty, use reward-model ensembles or uncertainty penalties, normalize for length, retrain the RM on adversarial examples the policy found, add rule-based or verifiable rewards where possible, and stop training earlier (reward overoptimization grows with steps).

---

### Q64. Scenario: the chatbot forgets earlier details after a dozen turns. How do you fix memory?

**A:** Check whether history is actually being sent and how it's truncated. Then use a token budget with a sliding window of recent turns plus a rolling summary of older ones; extract durable facts into structured memory; retrieve relevant past turns by similarity; and place key instructions in the system prompt so they're never truncated.

---

### Q65. Scenario: answers go wrong when a user changes subject mid-chat. How do you handle it?

**A:** Detect topic shifts (a classifier or embedding-similarity drop between turns), rewrite the query to be standalone, re-run retrieval for the new topic instead of reusing stale context, and segment memory by topic so irrelevant history doesn't pollute the prompt. Evaluate with multi-topic conversation test cases.

---

### Q66. Scenario: the QA bot answers even when the documents don't contain the answer. How do you detect that?

**A:** Add an explicit "not answerable" option in the prompt with examples; gate on retrieval relevance scores or a cross-encoder threshold; run an answerability classifier or LLM judge ("is the answer supported?"); check groundedness of the generated answer with NLI; and include unanswerable questions in eval and training data. Track abstention precision and recall.

---

### Q67. Scenario: summaries include facts that aren't in the source. How do you prevent it?

**A:** Lower temperature; instruct to use only source information; summarize chunk by chunk to avoid lost-in-the-middle; add a faithfulness check (extract claims, verify each against the source with NLI or a judge) and regenerate or drop unsupported claims; ask for supporting quotes; and evaluate with faithfulness metrics on a labeled set.

---

### Q68. Scenario: long outputs start looping and repeating phrases. What do you change?

**A:** Use sampling instead of greedy; apply repetition, frequency or presence penalties or no-repeat n-gram constraints; tune temperature and top-p; generate long outputs in planned sections; and check for degenerate prompts or fine-tuning data with repeated text.

---
