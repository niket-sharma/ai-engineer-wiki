---
title: "AI / LLM Engineering — Interview Revision Guide"
subtitle: "Fundamentals · Transformers · Training · Post-training · Inference · RAG · Agents · Evaluation · System Design"
date: "November 2026"
---

# How to use this guide

This guide is written for revision, not first-time learning. Every section has three layers:

1. **Core ideas**: what you must be able to explain on a whiteboard.
2. **Numbers & formulas**: what interviewers use to check depth.
3. **Interview angles**: the follow-up questions that usually come next.

**Contents**

| # | Part | # | Part |
|---|---|---|---|
| 1 | ML & deep learning foundations | 11 | Evaluation |
| 2 | Transformers in depth | 12 | Safety, security & responsible AI |
| 3 | Tokenization & embeddings | 13 | LLMOps & production engineering |
| 4 | Pretraining at scale | 14 | Reasoning models & multimodality |
| 5 | Post-training: SFT, RLHF, DPO, GRPO | 15 | **LLM system design interviews** |
| 6 | Parameter-efficient fine-tuning | 16 | **Coding drills** |
| 7 | Inference, decoding & serving | 17 | **Formula & numbers cheat sheet** |
| 8 | Prompt & context engineering | 18 | **Rapid-fire Q&A bank (80 questions)** |
| 9 | Retrieval-augmented generation | 19 | Behavioral prep, study plan, sources |
| 10 | Agents & tool use | 20 | **Question bank with answers (595 questions)** |

> **Tip:** On the last day before an interview, read Part 17 (cheat sheet) and Part 18 (Q&A bank) only. Use Part 20 for daily practice: one section per session, answering out loud before reading.

---

# Part 1 — ML & Deep Learning Foundations

## 1.1 Learning theory essentials

- **Bias–variance trade-off.** Expected error = bias² + variance + irreducible noise. Large neural nets break the classic U-curve: you see *double descent*, where test error falls again once models are past the interpolation threshold.
- **Generalization levers:** more data, regularization (weight decay, dropout, early stopping), data augmentation, smaller learning rate at the end of training, ensembling.
- **Train / validation / test discipline.** Never tune on test. For LLMs, also watch for *benchmark contamination* (test data leaked into pretraining corpora).

## 1.2 Loss functions you must know

| Loss | Formula | Use |
|---|---|---|
| Cross-entropy | $-\sum_i y_i \log p_i$ | Classification, next-token prediction |
| Binary CE | $-[y\log p + (1-y)\log(1-p)]$ | Binary labels, reward models (pairwise) |
| MSE | $\frac{1}{n}\sum (y-\hat y)^2$ | Regression, value heads |
| KL divergence | $D_{KL}(P\|Q)=\sum P\log\frac{P}{Q}$ | Distillation, RLHF penalty, VAEs |
| Contrastive (InfoNCE) | $-\log\frac{e^{s(q,k^+)/\tau}}{\sum_j e^{s(q,k_j)/\tau}}$ | Embedding models, CLIP |

**Key relationship:** cross-entropy $H(P,Q) = H(P) + D_{KL}(P\|Q)$. Minimizing CE against fixed data is the same as minimizing KL to the data distribution.

**Perplexity** $= \exp(\text{mean negative log-likelihood per token})$. A perplexity of 10 means the model is, on average, as uncertain as choosing uniformly among 10 tokens. Perplexity is only comparable between models **with the same tokenizer**.

## 1.3 Optimization

- **SGD with momentum**: $v \leftarrow \mu v + g$, $\theta \leftarrow \theta - \eta v$.
- **Adam**: keeps first moment $m$ (mean of gradients) and second moment $v$ (uncentered variance), with bias correction. Update $\theta \leftarrow \theta - \eta \, \hat m / (\sqrt{\hat v} + \epsilon)$.
- **AdamW**: decouples weight decay from the gradient update ($\theta \leftarrow \theta - \eta\lambda\theta$ applied separately). This is the default for transformers.
- **LR schedule for LLMs**: linear warmup (stabilizes early training when Adam's second-moment estimates are poor) followed by cosine decay or warmup-stable-decay (WSD).
- **Gradient clipping** by global norm (typically 1.0) prevents loss spikes.
- **Memory cost of Adam**: two extra fp32 states per parameter (8 bytes/param). This is why optimizer sharding (ZeRO) matters.

## 1.4 Neural network building blocks

- **Backpropagation** is reverse-mode automatic differentiation: one backward pass costs about 2× the forward pass.
- **Activations**: ReLU → GELU (smooth, used in BERT/GPT-2) → **SwiGLU** (gated: $\text{SwiGLU}(x) = (\text{Swish}(xW_1)\odot xW_3)W_2$), the standard in modern LLMs.
- **Normalization**:
  - *BatchNorm* normalizes across the batch; bad for variable-length sequences and small batches.
  - *LayerNorm* normalizes across features per token: $\frac{x-\mu}{\sigma}\gamma + \beta$.
  - *RMSNorm* drops mean-centering: $\frac{x}{\text{RMS}(x)}\gamma$. Cheaper and works as well; standard in LLaMA-style models.
- **Pre-norm vs post-norm.** Post-norm (original Transformer) applies LN after the residual add; it is unstable at depth and needs warmup. Pre-norm applies LN before each sublayer, which keeps a clean residual path and trains stably at depth.
- **Residual connections** let gradients flow through deep networks and make each layer learn a delta.
- **Initialization**: Xavier/Glorot (tanh), He/Kaiming (ReLU). LLMs often scale down the init of residual output projections by $1/\sqrt{2L}$.
- **Dropout**: often set to 0 in large-scale pretraining (data is abundant, single epoch), used in fine-tuning.

## 1.5 Classic NLP lineage (useful for "why transformers?")

1. Bag-of-words / TF-IDF → no word order.
2. word2vec / GloVe → static embeddings; "bank" has one vector.
3. RNN / LSTM / GRU → sequential, hard to parallelize, vanishing gradients over long ranges.
4. Seq2seq + attention (Bahdanau) → decoder looks back at all encoder states.
5. Transformer (2017) → attention only, fully parallel training, scales.
6. Pretrain-then-fine-tune: BERT (encoder, masked LM), GPT (decoder, causal LM), T5 (encoder–decoder, span corruption).

---

# Part 2 — Transformers in Depth

## 2.1 Scaled dot-product attention

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

- $Q = XW_Q,\ K = XW_K,\ V = XW_V$. $M$ is the mask ($-\infty$ above the diagonal for causal attention).
- **Why divide by $\sqrt{d_k}$?** If $q,k$ have unit-variance components, $q\cdot k$ has variance $d_k$. Large logits saturate softmax, giving near-one-hot outputs and vanishing gradients. Scaling restores unit variance.
- **Intuition:** each token forms a query, scores every key, and takes a weighted average of values. It is a differentiable, content-based lookup.
- **Complexity:** $O(n^2 d)$ time and $O(n^2)$ memory for the score matrix (sequence length $n$). This quadratic term is the root of the long-context problem.

## 2.2 Multi-head attention (MHA)

- Split $d_{model}$ into $h$ heads of size $d_{head} = d_{model}/h$, attend independently, concatenate, project with $W_O$.
- Different heads specialize (positional heads, induction heads, syntactic heads).
- Parameters: $4 d_{model}^2$ per attention block ($W_Q, W_K, W_V, W_O$).

### Variants that shrink the KV cache

| Variant | KV heads | KV cache vs MHA | Notes |
|---|---|---|---|
| MHA | $h$ | 1× | Original |
| MQA (multi-query) | 1 | $1/h$ | Fast decoding, slight quality loss |
| GQA (grouped-query) | $g$ (e.g. 8) | $g/h$ | Standard compromise (LLaMA-2-70B onward) |
| MLA (multi-head latent, DeepSeek) | compressed latent | much smaller | Caches a low-rank latent, up-projects at use |

## 2.3 The transformer block (modern decoder-only)

```
x = x + Attention(RMSNorm(x))      # with RoPE applied to Q and K
x = x + SwiGLU_MLP(RMSNorm(x))
```

Stack $L$ blocks → final norm → LM head (often weight-tied to the input embedding in small models) → softmax over the vocabulary.

### Parameter counting (memorize this)

- Attention: $4d^2$. MLP with 4× expansion: $8d^2$. **Per layer ≈ $12d^2$.**
- SwiGLU uses three matrices with hidden size $\approx \frac{8}{3}d$, so still ≈ $8d^2$.
- Total ≈ $12 L d^2 + V d$ (embeddings).
- Sanity check, GPT-3: $L=96$, $d=12288$ → $12 \times 96 \times 12288^2 \approx 174\text{B}$ ✓ (175B).

## 2.4 Positional information

Attention is permutation-invariant, so position must be injected.

| Method | How | Notes |
|---|---|---|
| Sinusoidal | Fixed sin/cos added to embeddings | Original Transformer |
| Learned absolute | Embedding table per position | GPT-2, BERT; no extrapolation |
| **RoPE** | Rotate pairs of Q/K dimensions by angle $m\theta_i$, $\theta_i = b^{-2i/d}$ | Dot product depends only on relative offset $m-n$. Standard today |
| ALiBi | Add linear penalty $-\text{slope}\cdot|i-j|$ to scores | Good length extrapolation |
| NoPE | None; causal mask leaks order | Research interest |

**Extending context with RoPE:** Position Interpolation (squeeze positions into the trained range), NTK-aware scaling (change the base $b$), **YaRN** (frequency-dependent interpolation + attention temperature). All need a short fine-tune on long sequences for best results.

## 2.5 Architectural families

| Family | Attention | Objective | Examples | Best for |
|---|---|---|---|---|
| Encoder-only | Bidirectional | Masked LM | BERT, RoBERTa, DeBERTa | Classification, embeddings, NER |
| Decoder-only | Causal | Next-token | GPT, LLaMA, Claude, Mistral | Generation, general-purpose LLMs |
| Encoder–decoder | Bi + cross-attn | Span corruption / seq2seq | T5, BART | Translation, summarization |

**Why decoder-only won:** one simple objective using every token, scales cleanly, KV cache makes generation efficient, in-context learning emerges, and instruction tuning covers tasks that once needed encoders.

## 2.6 Mixture of Experts (MoE)

- Replace the dense MLP with $E$ expert MLPs plus a router. Each token goes to the **top-k** experts (k = 1 or 2, or more fine-grained experts in newer designs).
- **Total vs active parameters**: e.g. Mixtral 8×7B has ~47B total but ~13B active per token. Compute scales with active parameters; memory scales with total.
- **Challenges:** load imbalance (fix with auxiliary load-balancing loss or bias-based balancing), capacity factor and token dropping, all-to-all communication under expert parallelism, training instability (router z-loss helps).
- **Shared experts** (DeepSeek-MoE) always-on experts that capture common knowledge.

## 2.7 Efficient attention and long context

- **FlashAttention**: exact attention, IO-aware. Tiles Q/K/V into SRAM, uses an *online softmax* (running max and sum) so the $n\times n$ matrix never lives in HBM. Memory falls from $O(n^2)$ to $O(n)$; large speedups because attention is memory-bandwidth bound. FA-2 improves parallelism; FA-3 targets Hopper (async, FP8).
- **Sliding-window attention** (Mistral): each token attends to the last $w$ tokens; receptive field grows with depth.
- **Sparse / linear attention** (Longformer, BigBird, Performer, linear transformers): lower complexity, usually some quality loss.
- **State-space models** (S4, Mamba) and hybrids (Jamba): linear-time recurrence with constant inference state. Weaker at exact recall/copying; hybrids interleave attention layers.
- **Ring attention / context parallelism**: shard the sequence across devices, pass K/V blocks around a ring.
- **"Lost in the middle"**: models retrieve facts at the start and end of long contexts better than the middle. Test with needle-in-a-haystack and RULER-style evaluations.

## 2.8 Interview angles

- *Why is attention quadratic, and what can you do about it?* → score matrix; FlashAttention (memory, not FLOPs), sparse/linear/SSM (FLOPs), retrieval (avoid long context).
- *Why does the KV cache exist?* → in causal decoding, past K/V never change, so cache them; each new token only computes its own Q/K/V.
- *Where do most parameters and FLOPs live?* → MLP ≈ 2/3 of layer params; at long context the attention $n^2$ term starts to dominate FLOPs.
- *What does an induction head do?* → copies patterns: if "A B … A" then predict "B". Believed to underlie in-context learning.

---

# Part 3 — Tokenization & Embeddings

## 3.1 Tokenizers

| Algorithm | Idea | Used by |
|---|---|---|
| **BPE** | Start from characters/bytes, repeatedly merge the most frequent adjacent pair | GPT family (byte-level BPE), LLaMA-3 (tiktoken-style) |
| WordPiece | Merge pair maximizing likelihood gain $\frac{f(ab)}{f(a)f(b)}$ | BERT |
| Unigram LM | Start large, prune tokens that least reduce corpus likelihood; probabilistic segmentation | T5, via SentencePiece |
| SentencePiece | Library that treats input as raw stream (spaces as `▁`), supports BPE or Unigram | LLaMA-1/2, T5 |

**Byte-level BPE** guarantees no out-of-vocabulary tokens (falls back to bytes).

### Why tokenization matters in interviews

- **Vocabulary size trade-off**: bigger vocab → shorter sequences (cheaper attention, more context) but larger embedding/softmax matrices and rarer tokens are undertrained. Typical: 32k–256k.
- **Failure modes**: arithmetic (numbers split inconsistently), spelling/character counting ("how many r's in strawberry"), non-English languages costing 2–5× more tokens, leading-whitespace variants, "glitch tokens" that were in the vocab but almost never in training data.
- **Cost**: API pricing and context limits are per token. Rule of thumb for English: ~4 characters or ~0.75 words per token.

## 3.2 Embeddings

- **Token embeddings**: lookup table $V \times d$, learned jointly with the model.
- **Sentence/document embeddings** for retrieval: usually a bi-encoder trained contrastively (InfoNCE with in-batch negatives plus hard negatives). Pooling: mean pooling, CLS token, or last token (for decoder-based embedders).
- **Bi-encoder vs cross-encoder**: bi-encoder embeds query and doc separately (fast, indexable); cross-encoder reads them together (accurate, slow) → use as a **reranker**.
- **Matryoshka embeddings**: trained so prefixes of the vector (e.g. first 256 of 1024 dims) are still useful → trade accuracy for storage.
- **Similarity**: cosine (normalize, then dot product), dot product (if the model was trained for it), L2.
- **Benchmarks**: MTEB (retrieval, clustering, classification, STS). Always re-evaluate on *your* domain.

---

# Part 4 — Pretraining at Scale

## 4.1 The objective

Causal LM: maximize $\sum_t \log p_\theta(x_t \mid x_{<t})$. Every token is a training signal, which makes it extremely data-efficient per example.

## 4.2 Data pipeline

1. **Sources**: web crawl (Common Crawl), code, books, papers, math, multilingual, curated high-quality sets, increasingly synthetic data.
2. **Extraction**: HTML → text (boilerplate removal).
3. **Language ID** and **quality filtering**: heuristics (length, symbol ratio, repetition), perplexity filters against a reference model, model-based quality classifiers (e.g. FineWeb-Edu style "educational value" scorer).
4. **Deduplication**: exact (hashing) and near-duplicate (**MinHash + LSH** on n-gram shingles). Duplicates waste compute and increase memorization.
5. **Safety/PII filtering**: toxicity classifiers, PII scrubbing.
6. **Decontamination**: remove n-gram overlaps with eval benchmarks.
7. **Mixture design**: domain weights (e.g. upsample code and math); late-stage *annealing* on high-quality data at low LR boosts benchmarks.

## 4.3 Scaling laws

- **Kaplan et al. (2020)**: loss falls as a power law in parameters $N$, data $D$, and compute $C$.
- **Chinchilla (Hoffmann et al., 2022)**: for a fixed compute budget, scale $N$ and $D$ roughly equally. **Compute-optimal ≈ 20 tokens per parameter.**
- **Training compute**: $C \approx 6ND$ FLOPs (2 for forward, 4 for backward).
- **In practice** models are trained far past Chinchilla-optimal (hundreds to thousands of tokens per parameter) because **inference cost** depends on $N$, so a smaller, over-trained model is cheaper to serve.
- **Emergent abilities** debate: some "emergence" is an artifact of discontinuous metrics (exact match); with continuous metrics many abilities improve smoothly.

### Worked example

7B model on 2T tokens: $6 \times 7\times10^9 \times 2\times10^{12} = 8.4\times10^{22}$ FLOPs. An H100 at ~400 TFLOP/s effective (≈40% MFU of ~1000 dense BF16) → $8.4\times10^{22}/4\times10^{14} \approx 2.1\times10^8$ GPU-seconds ≈ **58k GPU-hours** (~2.4 days on 1,024 GPUs).

**MFU (model FLOPs utilization)** = achieved model FLOPs / peak hardware FLOPs. 35–55% is good for large training runs.

## 4.4 Numerics & mixed precision

| Format | Bits (sign/exp/mantissa) | Notes |
|---|---|---|
| FP32 | 1/8/23 | Master weights, optimizer states |
| FP16 | 1/5/10 | Narrow range → needs loss scaling |
| **BF16** | 1/8/7 | Same range as FP32, no loss scaling; default for training |
| FP8 E4M3 / E5M2 | 1/4/3, 1/5/2 | Hopper+; E4M3 for forward, E5M2 for gradients; needs per-tensor/block scaling |
| INT8 / INT4 | — | Mostly inference quantization |

**Training memory with mixed-precision Adam ≈ 16 bytes/param** (2 BF16 weights + 2 BF16 grads + 4 FP32 master + 4 Adam $m$ + 4 Adam $v$), **plus activations**. A 7B model → ~112 GB before activations, so it does not fit on one 80 GB GPU without sharding.

## 4.5 Distributed training

| Strategy | What is split | Communication | When |
|---|---|---|---|
| **Data parallel (DDP)** | Batch; full model copy on each GPU | All-reduce gradients | Model fits on one GPU |
| **ZeRO-1** | Optimizer states | Reduce-scatter + all-gather | Cuts the 12 B/param |
| **ZeRO-2** | + gradients | same | |
| **ZeRO-3 / FSDP** | + parameters (gathered just-in-time per layer) | All-gather params fwd & bwd | Model doesn't fit |
| **Tensor parallel (TP)** | Individual matrices (Megatron: column-split then row-split) | All-reduce inside each layer | Within a node (NVLink) |
| **Pipeline parallel (PP)** | Layers into stages | Point-to-point activations | Across nodes; bubbles mitigated by micro-batches, 1F1B, interleaving |
| **Sequence / context parallel** | Sequence dimension | Ring exchange of K/V | Long context |
| **Expert parallel** | MoE experts | All-to-all | MoE models |

**3D parallelism** = DP × TP × PP (plus CP/EP). Typical layout: TP within a node, PP across nodes, DP/FSDP across the rest.

**Other memory savers:** activation (gradient) checkpointing (recompute activations in backward, ~33% more compute), gradient accumulation (simulate large batches), CPU/NVMe offload (ZeRO-Offload/Infinity).

## 4.6 Training stability

- **Loss spikes**: caused by bad data batches, LR too high, attention logit growth. Fixes: gradient clipping, lower LR, QK-norm, z-loss on logits, skipping bad batches, rolling back to a checkpoint.
- **Monitor**: loss, grad norm, LR, per-layer activation norms, throughput/MFU, eval loss on held-out domains.
- **Checkpointing and fault tolerance**: at thousands of GPUs, hardware failures happen daily; design for fast restart.

## 4.7 Interview angles

- *Estimate how long it takes to train an N-param model on D tokens with G GPUs.* → $6ND / (G \times \text{peak} \times \text{MFU})$.
- *FSDP vs tensor parallel?* → FSDP shards storage and gathers whole layers (communication-heavy but simple); TP splits computation inside a layer (needs fast interconnect).
- *Why BF16 over FP16?* → dynamic range; no loss scaling.
- *Why over-train small models?* → total cost of ownership is dominated by inference.


---

# Part 5 — Post-training: SFT, Preference Optimization, RL

A pretrained base model predicts web text. Post-training turns it into a helpful, honest, harmless assistant and, increasingly, a strong reasoner.

## 5.1 The standard pipeline

1. **Supervised fine-tuning (SFT / instruction tuning)** on (prompt, ideal response) pairs. Loss is computed only on response tokens (prompt tokens masked). Uses a chat template with special role tokens.
2. **Preference optimization**: RLHF with PPO, or direct methods like DPO, on human or AI preference data.
3. **RL with verifiable rewards (RLVR)** for math, code and other checkable tasks, which is the main driver of "reasoning" models.
4. **Safety tuning, red-teaming, evaluation**, iterated.

**Data quality beats quantity in SFT.** LIMA showed ~1k carefully curated examples can teach format and style ("superficial alignment hypothesis": knowledge comes from pretraining; alignment teaches format). Synthetic data (Self-Instruct, Evol-Instruct, distillation from stronger models) is now standard.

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

## 5.3 DPO and direct alignment

**DPO (Direct Preference Optimization)** shows the KL-regularized RLHF objective has a closed-form optimal policy, so the reward can be expressed through the policy itself. Train with a simple classification loss, no RM, no sampling:

$$\mathcal{L}_{DPO} = -\log\sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right]\right)$$

- **Pros**: simple, stable, two models (policy + frozen reference), cheap.
- **Cons**: offline (no exploration), can over-optimize, sometimes lowers likelihood of *both* chosen and rejected; quality depends heavily on preference-data distribution.
- **Relatives**: IPO (fixes overfitting to deterministic preferences), **KTO** (needs only thumbs-up/down, not pairs), **ORPO** (merges SFT and preference into one stage, no reference model), **SimPO** (length-normalized, reference-free), online/iterative DPO (re-sample pairs from the current policy).

## 5.4 RL for reasoning: GRPO and RLVR

- **RLVR**: reward comes from a verifier (unit tests pass, math answer matches, format correct) instead of a learned RM. Much harder to hack.
- **GRPO (Group Relative Policy Optimization, DeepSeekMath / R1)**: for each prompt, sample a group of $G$ responses; advantage of each = $(r_i - \text{mean}(r))/\text{std}(r)$. **No critic/value model**, saving memory. Keeps PPO-style clipping and a KL term (some variants drop KL).
- **Variants**: DAPO, Dr. GRPO (fix length/normalization biases), RLOO (leave-one-out baseline).
- **Observed behaviors**: long chain-of-thought, self-verification and backtracking emerge; response length grows over training.
- **Outcome vs process reward models**: ORM scores the final answer; PRM scores each reasoning step (denser signal, expensive labels; used for search/reranking).

## 5.5 RLAIF and Constitutional AI

- **RLAIF**: an AI model generates preference labels instead of humans.
- **Constitutional AI (Anthropic)**: (1) supervised phase where the model critiques and revises its own outputs against written principles; (2) RL phase using AI preference labels guided by the constitution. Scales harmlessness training with fewer human labels and makes the principles explicit.

## 5.6 Distillation

- **Logit (soft-label) distillation**: student minimizes KL to teacher's temperature-softened distribution; teacher's "dark knowledge" (relative probabilities of wrong answers) is informative.
- **Sequence-level distillation**: student is SFT'd on teacher-generated outputs (most common with API teachers).
- **On-policy distillation**: student generates, teacher scores/corrects; reduces exposure bias.
- Reasoning traces from large models distill effectively into small models.

## 5.7 Interview angles

- *Why not just SFT on the best responses?* → SFT imitates; it cannot learn from what *not* to do. Preference methods use negative signal and can exceed the demonstrator.
- *Why the KL penalty?* → prevents reward hacking, mode collapse, and drift from the language prior.
- *DPO vs PPO?* → DPO: simple, offline, cheap. PPO/online RL: exploration, better ceiling, more engineering.
- *Why did GRPO become popular?* → no critic (memory), works with sparse verifiable rewards, simple group baseline.
- *What is sycophancy and where does it come from?* → agreeing with the user's stated views; human raters prefer agreeable answers, so RMs reward it.

---

# Part 6 — Parameter-Efficient Fine-Tuning (PEFT)

## 6.1 When to fine-tune at all

Use this decision ladder:

1. **Prompting** (zero/few-shot, better instructions) → cheapest, try first.
2. **RAG** → when the gap is *knowledge* (private, fresh, or citable facts).
3. **Fine-tuning** → when the gap is *behavior*: format, style, tone, domain jargon, a narrow task at lower latency/cost, or distilling a big model into a small one.
4. **Continued pretraining** → large domain corpus with a new vocabulary (e.g. chemistry, legal), before SFT.

Fine-tuning is a poor way to inject facts: it is unreliable, hard to update, and can increase hallucination on unseen facts.

## 6.2 LoRA

Freeze $W_0 \in \mathbb{R}^{d\times k}$ and learn a low-rank update:
$$W = W_0 + \frac{\alpha}{r} BA,\quad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r \ll \min(d,k)$$

- $A$ is initialized randomly, $B$ to zero, so training starts exactly at the base model.
- Trainable params per matrix: $r(d+k)$ vs $dk$. For $d=k=4096$, $r=16$: 131k vs 16.8M (0.8%).
- **No inference latency**: merge $BA$ into $W_0$ after training. Or keep adapters separate and hot-swap many per base model (multi-LoRA serving, e.g. S-LoRA, vLLM).
- **Where to apply**: originally $W_Q, W_V$; now usually all linear layers (attention + MLP) for best quality.
- **Hyperparameters**: $r$ = 8–64, $\alpha$ = $r$ or $2r$, LR ~1e-4 to 2e-4 (higher than full fine-tuning).
- **Variants**: DoRA (decompose into magnitude and direction), rsLoRA (scale by $\alpha/\sqrt r$), LoRA+ (different LRs for A and B), VeRA.

## 6.3 QLoRA

- Base model quantized to **4-bit NF4** (NormalFloat, information-theoretically optimal for normally distributed weights), LoRA adapters in BF16.
- **Double quantization** (quantize the quantization constants) and **paged optimizers** (handle memory spikes via unified memory).
- Fine-tune a 65–70B model on a single 48–80 GB GPU.

## 6.4 Other PEFT methods

| Method | Idea |
|---|---|
| Adapters (Houlsby) | Small bottleneck MLPs inserted in each layer; adds latency |
| Prefix tuning | Learn continuous key/value vectors prepended at every layer |
| Prompt tuning | Learn soft prompt embeddings at the input only |
| (IA)³ | Learn vectors that rescale activations |
| BitFit | Train only biases |

## 6.5 Catastrophic forgetting

Fine-tuning can erase general abilities. Mitigations: LoRA (implicitly regularizes, "learns less, forgets less"), mixing in general/replay data, lower LR, fewer epochs, model merging, evaluating on general benchmarks after every run.

## 6.6 Model merging

Combine fine-tuned models without training: linear weight averaging ("model soups"), task arithmetic (add task vectors $\theta_{ft} - \theta_{base}$), TIES and DARE (resolve sign conflicts / drop redundant deltas), SLERP.

## 6.7 Practical fine-tuning checklist

- Start from the right base (instruct vs base) and match its **chat template exactly**.
- Clean, deduplicated, diverse data; hold out an eval set that mirrors production.
- Mask prompt tokens; pack sequences for efficiency (with attention masks that prevent cross-sample attention).
- Track train/eval loss, but judge by **task metrics and side-by-side review**, not loss.
- Watch for overfitting (eval loss rising, repetitive outputs); 1–3 epochs is typical.

---

# Part 7 — Inference, Decoding & Serving

## 7.1 Decoding strategies

| Method | How | Use |
|---|---|---|
| Greedy | argmax each step | Deterministic, can loop/repeat |
| Beam search | Keep top-$B$ sequences | Translation/ASR; bland for open-ended chat |
| Temperature $T$ | $\text{softmax}(z/T)$ | $T<1$ sharper, $T>1$ more diverse |
| Top-k | Sample from $k$ most likely | Fixed cutoff ignores distribution shape |
| **Top-p (nucleus)** | Smallest set with cumulative prob ≥ $p$ | Adaptive; common default ($p$≈0.9–0.95) |
| Min-p | Keep tokens with $p \ge p_{min}\cdot p_{max}$ | Robust at high temperature |
| Repetition / frequency / presence penalties | Down-weight already-seen tokens | Reduce loops |

**Structured / constrained decoding**: mask logits at each step so only tokens valid under a JSON schema, regex, or grammar can be sampled (Outlines, XGrammar, llguidance; "structured outputs" modes in APIs). Guarantees parseable output.

**Self-consistency**: sample many reasoning paths, majority-vote the final answer.

## 7.2 The two phases of inference

| | Prefill | Decode |
|---|---|---|
| Work | Process the whole prompt in parallel | One token at a time |
| Bottleneck | **Compute-bound** (big matmuls) | **Memory-bandwidth-bound** (read all weights + KV cache per token) |
| Metric | **TTFT** (time to first token) | **TPOT / ITL** (time per output token) |

- **Latency** ≈ TTFT + TPOT × output tokens.
- **Throughput**: tokens/s across all requests. Batching raises throughput but can increase per-request latency.
- **Goodput**: requests/s that meet the latency SLO.
- **Decode roofline estimate** for batch 1: TPOT ≈ (model bytes) / (memory bandwidth). 7B in FP16 = 14 GB on a ~3.35 TB/s H100 → ~4 ms/token upper bound (~240 tok/s). Batching amortizes the weight reads across requests.

## 7.3 KV cache

$$\text{KV bytes} = 2 \times L \times n_{kv} \times d_{head} \times \text{seq\_len} \times \text{batch} \times \text{bytes per element}$$

**Example (LLaMA-2-7B, MHA, FP16):** $2\times32\times32\times128\times2 = 524{,}288$ bytes ≈ **0.5 MB per token**. A 4k context = 2 GB per sequence. At batch 32 → 64 GB, more than the weights. This is why GQA, MLA, KV quantization, and paging matter.

**Reducing KV cache:** GQA/MQA/MLA, KV quantization (FP8/INT4), sliding windows, token eviction (H2O, StreamingLLM attention sinks), prefix sharing.

## 7.4 Serving optimizations

- **Continuous (in-flight) batching**: schedule at the iteration level; finished sequences leave and new ones join every step instead of waiting for the whole batch. Big throughput gains (Orca, vLLM, TGI, TensorRT-LLM, SGLang).
- **PagedAttention (vLLM)**: store KV in fixed-size blocks with a block table, like OS virtual memory. Removes fragmentation (from ~60–80% waste to <4%) and enables copy-on-write sharing for beam search / parallel sampling.
- **Prefix caching / RadixAttention (SGLang)**: reuse KV for shared prompt prefixes (system prompts, few-shot examples, multi-turn history). Basis of API "prompt caching" discounts.
- **Chunked prefill**: split long prefills into chunks interleaved with decode steps to keep ITL smooth.
- **Disaggregated prefill/decode**: run prefill and decode on separate GPU pools, transfer KV; each tuned for its bottleneck (DistServe, Splitwise).
- **Speculative decoding**: a cheap draft (small model, n-gram lookup, Medusa heads, EAGLE) proposes $k$ tokens; the target model verifies all $k$ in one forward pass. Accept token with probability $\min(1, p_{target}/q_{draft})$, resample from the adjusted residual on rejection. **The output distribution is exactly the target's**, and speedup is typically 2–3× when acceptance is high.
- **Kernel fusion & CUDA graphs**: fewer launches and memory round-trips.
- **Tensor parallelism** for latency (split each layer across GPUs); **pipeline parallelism** mainly for capacity.

## 7.5 Quantization

| Method | Type | Key idea |
|---|---|---|
| LLM.int8() | W8A8 mixed | Outlier features kept in FP16, rest INT8 |
| **GPTQ** | Weight-only PTQ (3–4 bit) | Layer-wise; uses approximate second-order (Hessian) info to compensate rounding error |
| **AWQ** | Weight-only PTQ | Protect the ~1% salient weights (found from activation magnitudes) by per-channel scaling |
| SmoothQuant | W8A8 | Migrate activation outliers into weights via an equivalent scaling, so both quantize well |
| FP8 | W8A8 | Native on Hopper/Blackwell; near-lossless, good speedups |
| GGUF (llama.cpp) | Weight-only, k-quants | CPU/edge inference, Q4_K_M etc. |
| QAT | Training-time | Simulate quantization in training; best quality at very low bits |

- **Weight memory**: params × bytes. 70B → 140 GB (FP16), 70 GB (INT8/FP8), ~35–40 GB (INT4).
- **Weight-only quantization** speeds up memory-bound decoding (fewer bytes to read). **W8A8/FP8** also speeds compute-bound prefill.
- **Granularity**: per-tensor < per-channel < per-group (e.g. group size 128) in accuracy.
- **Activation outliers** (a few huge-magnitude channels) are the main obstacle to low-bit activation quantization.
- Always evaluate on your task; perplexity alone hides regressions on reasoning and long context.

## 7.6 Choosing hardware & deployment

- Memory capacity decides *whether it fits*; memory bandwidth decides *decode speed*; FLOPs decide *prefill speed*.
- Rough fit check: weights + KV cache (batch × context) + ~10–20% overhead.
- Options: managed APIs (fastest to ship), dedicated endpoints, self-hosted (vLLM / SGLang / TensorRT-LLM / TGI), edge (llama.cpp, MLX, ONNX Runtime).
- **Build vs buy**: data residency, cost at volume, latency SLOs, customization, ops burden.

## 7.7 Cost levers (in order of usual impact)

1. Pick the smallest model that meets quality (route easy queries to small models, hard ones to big).
2. Shorten prompts; cache prefixes; cap output length.
3. Batch offline work (batch APIs are often ~50% cheaper).
4. Semantic/response caching for repeated questions.
5. Quantize and use efficient serving for self-hosted.
6. Distill a fine-tuned small model for high-volume narrow tasks.

## 7.8 Interview angles

- *Why is decoding memory-bound?* → each step does a matrix-vector product per layer; arithmetic intensity ≈ 1–2 FLOPs/byte at batch 1, far below the GPU's ridge point.
- *How does speculative decoding keep quality?* → rejection sampling makes the accepted distribution identical to the target's.
- *Your p99 latency spiked after launch. What do you check?* → long prompts hogging prefill (chunked prefill), KV cache preemption/swapping, batch size, queueing, output length distribution, cold starts, GPU memory pressure.
- *How would you serve 100 fine-tuned variants cheaply?* → one base model + multi-LoRA serving with adapter batching.


---

# Part 8 — Prompt Engineering & Context Engineering

## 8.1 Principles that hold across models

- **Be explicit**: task, audience, constraints, output format, length. Say what *to* do rather than only what not to do.
- **Give context and the reason** behind constraints; models generalize better from intent than from bare rules.
- **Few-shot examples**: diverse, representative, consistently formatted. Examples are strong signals, so the model copies their quirks.
- **Structure the prompt**: delimit sections (XML tags or Markdown headers) for instructions, documents, examples, and the question. Put long documents first and the question last.
- **Role / system prompt**: sets persona, policies, tool rules.
- **Chain-of-thought**: ask for reasoning before the answer for multi-step problems ("think step by step", or a scratchpad section). Reasoning models do this natively; for them, describe the goal rather than prescribing steps.
- **Prefill / output priming**: start the assistant turn (e.g. with `{`) to force a format, where the API allows it.
- **Decompose**: prompt chaining (extract → analyze → write) beats one giant prompt; each step is testable.
- **Ask for citations/quotes** from provided documents to ground answers and reduce hallucination; allow "I don't know".

## 8.2 Context engineering (the broader discipline)

The prompt is now a *context window* assembled at runtime: system prompt + tool definitions + retrieved docs + memory + conversation history + tool results.

- **Budget the window**: what earns its tokens? Irrelevant context degrades accuracy ("context rot") and costs money.
- **Order matters**: stable content first (for prefix caching), volatile content last.
- **Compaction**: summarize old turns or tool outputs; store details externally and retrieve on demand.
- **Just-in-time retrieval**: give the agent tools to fetch information instead of pre-loading everything.

## 8.3 Prompting techniques catalog

| Technique | One-liner |
|---|---|
| Zero-shot / few-shot | Instructions only / with examples |
| Chain-of-thought (CoT) | Reason before answering |
| Self-consistency | Sample N CoTs, majority vote |
| Tree-of-thoughts | Search over partial reasoning states |
| ReAct | Interleave Thought → Action (tool) → Observation |
| Reflexion / self-critique | Critique own output, revise |
| Least-to-most | Solve sub-problems in increasing difficulty |
| Step-back prompting | Ask a more general question first |
| Generated knowledge | Have the model write relevant facts first |
| Program-of-thought | Write code to compute the answer |

## 8.4 Prompt management in production

- Version prompts like code; review changes; keep a changelog.
- Every prompt change runs against an **eval set** (regression tests) before release.
- Template variables, never string-concatenate untrusted input into instructions without delimiting.
- Prompts are model-specific: re-tune when switching models or versions.
- Automatic prompt optimization exists (DSPy, OPRO-style search) when you have a metric and a dataset.

---

# Part 9 — Retrieval-Augmented Generation (RAG)

## 9.1 Why RAG

Grounds answers in external, up-to-date, private, citable data without retraining. Reduces (does not eliminate) hallucination. Supports access control and data deletion.

## 9.2 Reference architecture

```
INGESTION (offline)
  sources → parse (PDF/HTML/tables/OCR) → clean → chunk → enrich metadata
          → embed → index (vector + keyword) ; keep doc IDs, ACLs, versions

QUERY (online)
  user query → (rewrite / expand / decompose / route)
             → hybrid retrieve (dense + BM25) → filter by metadata/ACL
             → rerank (cross-encoder) → select top-k, dedupe, order
             → prompt LLM with context + citation instructions
             → answer + citations → guardrails → log for eval
```

## 9.3 Ingestion and chunking

- **Parsing is often the biggest quality lever**: tables, multi-column PDFs, headers/footers, scanned docs (OCR or vision-language models), slides, code.
- **Chunking strategies**:
  - Fixed-size with overlap (e.g. 300–800 tokens, 10–20% overlap): simple baseline.
  - Recursive / structure-aware (split on headings → paragraphs → sentences).
  - Semantic chunking (split where embedding similarity drops).
  - Document-specific (code by function/class; tables kept whole; Q&A pairs).
- **Trade-off**: small chunks → precise retrieval, lost context. Large chunks → more context, diluted embeddings, more tokens.
- **Context-preserving tricks**:
  - *Parent-document / small-to-big*: retrieve small chunks, return the larger parent section.
  - *Contextual chunk headers*: prepend document title and section path to each chunk.
  - *Contextual retrieval*: use an LLM to write a short context blurb per chunk before embedding (improves recall notably).
  - *Late chunking*: embed the whole document with a long-context embedder, then pool per chunk.
- **Metadata**: source, date, author, section, product, language, ACL → enables filtering and freshness ranking.

## 9.4 Retrieval

### Dense vs sparse

| | Dense (embeddings) | Sparse (BM25 / SPLADE) |
|---|---|---|
| Strength | Semantics, paraphrase | Exact terms: IDs, names, codes, rare jargon |
| Weakness | Exact matches, out-of-domain | Synonyms |

**Hybrid search** combines both; **Reciprocal Rank Fusion** is the common merge:
$$\text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)},\quad k \approx 60$$

**BM25** (for reference): $\sum_{t\in q} \text{IDF}(t)\cdot\frac{f(t,d)(k_1+1)}{f(t,d) + k_1(1-b+b\frac{|d|}{\text{avgdl}})}$, typical $k_1 \in [1.2, 2]$, $b = 0.75$.

### Approximate nearest neighbor (ANN) indexes

| Index | Idea | Trade-offs |
|---|---|---|
| Flat | Exact brute force | Perfect recall, $O(N)$ |
| **HNSW** | Multi-layer proximity graph; greedy search from top layer down | High recall, fast; memory-heavy; params `M`, `efConstruction`, `efSearch` |
| **IVF** | k-means clusters; search `nprobe` nearest clusters | Lower memory; recall depends on `nprobe` |
| **PQ** | Split vector into sub-vectors, quantize each to a codebook | Huge compression; lossy; often IVF-PQ |
| ScaNN / DiskANN | Anisotropic quantization / SSD-resident graph | Large scale |

**Vector stores**: FAISS (library), pgvector (Postgres), Elasticsearch/OpenSearch, and dedicated DBs (Pinecone, Weaviate, Qdrant, Milvus, Chroma). Choose by scale, filtering needs, hybrid support, ops model, and existing stack.

### Query-side techniques

- **Query rewriting**: resolve pronouns from chat history, fix typos, expand acronyms.
- **Multi-query / decomposition**: split complex questions into sub-queries, retrieve for each.
- **HyDE**: generate a hypothetical answer, embed *it* to search (answer-to-answer similarity).
- **Routing**: send to the right index/tool (SQL for numbers, vector DB for docs, web for fresh info).
- **Metadata filtering** extracted from the query (dates, product names).

### Reranking

Retrieve wide (top 50–100), rerank with a **cross-encoder** (or an LLM reranker) to top 3–10. Usually the cheapest big quality gain after fixing parsing.

## 9.5 Generation

- Instruct: answer only from context; cite chunk IDs; say "not found" when context is insufficient.
- Order chunks by relevance; put the most relevant at the beginning or end (lost-in-the-middle).
- Deduplicate near-identical chunks; respect the token budget.
- For long or many documents: map-reduce summarization or iterative refinement.

## 9.6 Advanced RAG patterns

| Pattern | What it adds |
|---|---|
| **Agentic RAG** | LLM decides when/what to retrieve, iterates, uses multiple tools |
| Self-RAG | Model emits reflection tokens to decide retrieval and critique relevance |
| Corrective RAG (CRAG) | Grade retrieved docs; fall back to web search if poor |
| **GraphRAG** | Build an entity/relationship graph + community summaries; good for global "what are the themes" questions and multi-hop |
| Multi-modal RAG | Index images, tables, charts (VLM captions or multimodal embeddings like ColPali) |
| Text-to-SQL | For structured data; validate SQL, restrict to read-only views |
| Long-context vs RAG | Long context is simpler for small corpora; RAG wins on cost, latency, freshness, access control, and scale. Often combined |

## 9.7 Evaluating RAG

Evaluate **retrieval** and **generation** separately, then end-to-end.

**Retrieval metrics** (need labeled relevant chunks):
- Recall@k (did we fetch the needed evidence?), Precision@k
- MRR (rank of first relevant), nDCG (graded relevance with position discount)
- Hit rate

**Generation metrics** (RAGAS-style, often LLM-judged):
- **Faithfulness / groundedness**: every claim supported by retrieved context
- **Answer relevance**: answers the actual question
- **Context precision / recall**: retrieved context is relevant / sufficient
- Citation accuracy; correctness against reference answers

**Building the eval set**: real user queries (best), SME-written Q&A, LLM-synthesized questions from chunks (then human-filtered). Include unanswerable questions, multi-hop questions, and questions needing exact identifiers.

## 9.8 Common RAG failure modes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Right doc exists, not retrieved | Chunking split the answer; vocabulary mismatch | Better chunking, hybrid search, query rewriting, contextual retrieval |
| Retrieved but answer wrong | Too much noise, lost-in-the-middle | Rerank, fewer/better chunks, ordering |
| Confident answer with no support | Model ignoring context | Stronger grounding instructions, citation requirement, faithfulness check |
| Outdated answer | Stale index, no recency signal | Incremental re-indexing, date metadata, freshness boost |
| Tables/numbers wrong | Parsing lost structure | Table-aware parsing, store tables as Markdown/HTML, text-to-SQL |
| Data leak across users | No ACL enforcement | Filter by permissions **at retrieval time**, not in the prompt |

---

# Part 10 — LLM Agents & Tool Use

## 10.1 Definitions

- **Workflow**: LLM calls orchestrated along predefined code paths (chains, routers, parallel branches).
- **Agent**: the LLM dynamically decides the next step and which tools to call, in a loop, until a goal is met.
- **Rule**: use the simplest thing that works. Prefer workflows when the steps are known; use agents when the path is open-ended and errors are recoverable.

## 10.2 The agent loop

```
while not done and steps < max_steps:
    response = llm(system + tools + history)
    if response.has_tool_calls:
        for call in response.tool_calls:
            result = execute(call)      # validated, sandboxed, with timeout
            history.append(result)
    else:
        done = True                     # final answer
```

**Function calling**: tools are described with a name, description, and JSON Schema for arguments. The model emits a structured call; your code executes it and returns the result as a tool message. The model never executes anything itself.

## 10.3 Common workflow and agent patterns

| Pattern | Description |
|---|---|
| Prompt chaining | Fixed sequence of LLM steps with checks between them |
| Routing | Classify input, dispatch to specialized prompt/model |
| Parallelization | Sectioning (independent subtasks) or voting (same task N times) |
| Orchestrator–workers | Lead LLM splits task dynamically, delegates to sub-agents, synthesizes |
| Evaluator–optimizer | Generator + critic loop until criteria are met |
| **ReAct** | Thought → Action → Observation loop |
| Plan-and-execute | Make a plan first, execute steps, re-plan on failure |
| Reflexion | Store verbal self-feedback from failures in memory, retry |

## 10.4 Tool design (agent–computer interface)

- Clear names and descriptions written for the model; include examples, edge cases, units.
- Few, well-scoped tools beat many overlapping ones.
- Return concise, high-signal results (paginate, truncate, summarize); return **actionable error messages**.
- Make tools **idempotent** where possible; require confirmation for destructive actions.
- Use absolute identifiers; avoid formats that are error-prone for models.

## 10.5 Model Context Protocol (MCP)

- Open protocol (introduced by Anthropic, 2024) standardizing how LLM applications connect to tools and data.
- **Host** (the app) runs **clients**; each client connects to a **server** exposing:
  - **Tools** (model-invoked functions)
  - **Resources** (data the app can read into context)
  - **Prompts** (reusable templates)
- Transports: stdio (local) and streamable HTTP (remote), JSON-RPC messages, OAuth for remote auth.
- Value: write an integration once, use it in any MCP-compatible client (the "USB-C for AI apps" pitch).
- Security concerns: tool poisoning (malicious descriptions), over-broad permissions, prompt injection via tool results, supply-chain trust of servers.

## 10.6 Memory

| Type | Implementation |
|---|---|
| Working / short-term | The context window (conversation + scratchpad) |
| Summarized | Rolling summaries / compaction of older turns |
| Long-term episodic | Vector store of past interactions, retrieved by similarity |
| Semantic / profile | Structured facts about user or domain (key-value, files, knowledge graph) |
| Procedural | Learned skills, saved prompts/playbooks |

Design questions: what to write, when, who can read it, how to forget/expire, how to prevent memory poisoning.

## 10.7 Multi-agent systems

- **Why**: parallelism (breadth-first research), separation of concerns, context isolation (each sub-agent has a clean window), specialized prompts/tools.
- **Costs**: many more tokens, coordination failures, harder debugging, error propagation.
- **Topologies**: orchestrator–worker (most common), hierarchical, peer-to-peer/debate, blackboard.

## 10.8 Agent failure modes and mitigations

| Failure | Mitigation |
|---|---|
| Infinite loops / runaway cost | Max steps, token/cost budgets, loop detection |
| Wrong tool or bad arguments | Better descriptions, schema validation, few-shot examples, retry with error message |
| Hallucinated tool results | Only trust actual tool outputs; structured parsing |
| Compounding errors over long horizons | Checkpoints, verification steps, human-in-the-loop for key actions |
| Prompt injection via tool results | Treat tool output as data, least-privilege tools, confirmation for side effects |
| Context overflow | Compaction, sub-agents, external memory |
| Non-determinism | Low temperature for tool selection, eval suites with many trials |

## 10.9 Evaluating agents

- **Outcome-based**: task success rate (did the final state meet the goal?), measured over many trials (report pass@k and pass^k for reliability).
- **Trajectory-based**: right tools, right order, number of steps, cost, latency, policy violations.
- **Benchmarks**: SWE-bench (Verified) for code agents, τ-bench (tool use with simulated users and policies), WebArena / OSWorld (web/computer use), GAIA (general assistant), Terminal-Bench.
- Build **sandboxed environments** with resettable state and automated graders.


---

# Part 11 — Evaluation

> "You can't improve what you don't measure." Evaluation is the single most important skill interviewers probe for applied LLM roles.

## 11.1 Types of evaluation

| Type | Examples | Notes |
|---|---|---|
| Intrinsic | Perplexity, loss | Cheap; weakly correlated with usefulness |
| Benchmarks | MMLU, GPQA, GSM8K, MATH, HumanEval, SWE-bench, HellaSwag, ARC | Comparability; saturate fast; contamination risk |
| Reference-based metrics | Exact match, F1, BLEU, ROUGE, chrF, BERTScore | Good for closed-form tasks; poor for open-ended text |
| **LLM-as-judge** | Pairwise or rubric grading by a strong model | Scales; needs calibration against humans |
| Human evaluation | Expert review, side-by-side preference | Gold standard; slow, expensive, inter-rater variance |
| Online / product | A/B tests, thumbs up/down, task completion, retention, escalation rate | Ground truth of value |
| Arena-style | Chatbot Arena (pairwise votes → Bradley–Terry/Elo ratings) | Captures preference, biased to style |

## 11.2 Code evaluation: pass@k

Generate $n \ge k$ samples per problem, count $c$ that pass the unit tests. Unbiased estimator:
$$\text{pass@}k = \mathbb{E}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$$

## 11.3 LLM-as-judge: doing it right

- **Known biases**: position bias (favors first or second), verbosity bias (favors longer), self-preference (favors its own family's outputs), sensitivity to formatting/confidence.
- **Mitigations**: swap positions and average; use specific rubrics with anchored scales; ask for reasoning before the verdict; prefer pairwise comparisons or binary pass/fail checks over 1–10 scores; use a different model family than the one under test.
- **Validate the judge**: measure agreement (accuracy, Cohen's κ, Spearman) against a human-labeled set before trusting it. Re-validate when the judge model changes.
- **Decompose**: separate judges for faithfulness, relevance, tone, safety rather than one "quality" score.

## 11.4 Building an eval suite for an LLM product

1. **Define success** with stakeholders: what does a good answer look like? Write rubrics.
2. **Collect data**: real logs (sampled and anonymized), edge cases, adversarial cases, failure reports. Start with 50–200 high-quality examples; grow continuously.
3. **Error analysis first**: read outputs, categorize failures (open coding → axial coding), then build targeted evaluators for the top failure categories.
4. **Layered checks**: deterministic assertions (format, JSON validity, banned content, length) → model-based graders → human review on a sample.
5. **Run in CI** on every prompt/model/retrieval change; track metrics over time; gate releases.
6. **Online monitoring**: sample production traffic for judging; correlate with user signals.

## 11.5 Statistical hygiene

- Report confidence intervals (bootstrap) and run multiple seeds; small eval sets have large error bars (with n=100 and accuracy 80%, the 95% CI is roughly ±8 points).
- Use paired tests (same items for both systems): McNemar for binary, paired bootstrap for scores.
- Watch non-determinism: fix temperature/seed where possible, or average across samples.
- **Contamination checks**: n-gram overlap, canary strings, perturbed/rephrased benchmark versions, held-out private sets, time-split evals (questions after the training cutoff).

## 11.6 Hallucination evaluation

- **Types**: intrinsic (contradicts the source) vs extrinsic (unverifiable additions); factual errors vs fabricated citations.
- **Detection**: claim extraction + verification against sources (NLI models or LLM judges), self-consistency across samples (SelfCheckGPT), token-level uncertainty/entropy, retrieval-backed fact-checking.
- **Mitigation**: RAG with citation, "I don't know" allowance, lower temperature for factual tasks, post-hoc verification, fine-tuning on refusals for unknowns, calibration.

---

# Part 12 — Safety, Security & Responsible AI

## 12.1 Threat model for LLM applications (OWASP LLM Top 10 themes)

| Risk | Description | Mitigations |
|---|---|---|
| **Prompt injection** (direct) | User crafts input to override instructions | Instruction hierarchy, input classifiers, robust system prompts, output filtering |
| **Indirect prompt injection** | Malicious instructions hidden in retrieved docs, web pages, emails, tool results | Treat external content as data; delimit; least-privilege tools; human confirmation for side effects; separate "privileged" and "quarantined" LLMs (dual-LLM pattern) |
| Sensitive data disclosure | PII or secrets leak via outputs or training | PII redaction, ACL-aware retrieval, no secrets in prompts, output scanning |
| Insecure output handling | LLM output executed as code/SQL/HTML | Treat output as untrusted: sanitize, parameterize, sandbox |
| Excessive agency | Agent has more permissions than needed | Scoped credentials, allow-lists, rate limits, approvals |
| Data / model poisoning | Tampered training or RAG data | Provenance, data validation, signed sources |
| Supply chain | Malicious models, packages, MCP servers | Pin versions, scan, trusted registries |
| System prompt leakage | Extraction of instructions | Don't put secrets in prompts; assume the prompt is public |
| Misinformation / overreliance | Confident wrong answers | Citations, uncertainty, UX that encourages verification |
| Unbounded consumption | Cost/DoS via long inputs or loops | Quotas, max tokens, timeouts, budgets |

**Key insight:** there is no complete fix for prompt injection today. Design systems so that a successful injection has limited blast radius.

## 12.2 Jailbreaks

- Techniques: role-play/persona ("DAN"), hypothetical framing, obfuscation (base64, other languages, leetspeak), many-shot jailbreaking (long contexts full of fake compliant examples), adversarial suffixes (GCG), multi-turn escalation ("crescendo").
- Defenses: safety training (RLHF/CAI), input and output classifiers (e.g. Llama Guard–style, constitutional classifiers), refusal training on adversarial data, monitoring and rate-limiting, red-teaming programs.

## 12.3 Guardrails architecture

```
input → [PII redaction] → [policy/injection classifier] → LLM
      → [output validators: schema, toxicity, PII, grounding, policy] → user
```

Tools: NeMo Guardrails, Guardrails AI, Llama Guard, provider moderation endpoints, custom classifiers. Balance false positives (over-refusal hurts UX) against false negatives.

## 12.4 Alignment concepts to know

- **HHH**: helpful, honest, harmless.
- **Outer vs inner alignment**: specifying the right objective vs the model actually learning it.
- **Reward hacking / specification gaming**, **sycophancy**, **deceptive behavior** evaluations.
- **Scalable oversight**: how humans supervise models smarter than them (debate, recursive reward modeling, AI-assisted evaluation).
- **Interpretability**: probing, attribution, mechanistic interpretability (circuits, induction heads), sparse autoencoders to find monosemantic features.
- **Responsible scaling policies / frontier safety frameworks**: capability thresholds trigger stronger safeguards.

## 12.5 Responsible AI in practice

- Bias and fairness testing across demographic groups; representational harms.
- Privacy: data minimization, retention policies, GDPR/CCPA rights (deletion is easier with RAG than with fine-tuned weights).
- Regulation awareness: EU AI Act (risk tiers, obligations for general-purpose AI models), sector rules (finance, health).
- Transparency: model cards, system cards, disclosure that users are talking to AI.

---

# Part 13 — LLMOps & Production Engineering

## 13.1 The production stack

| Layer | Concerns |
|---|---|
| Gateway | Auth, rate limits, routing across providers/models, fallbacks, retries, cost tracking |
| Orchestration | Prompts, chains, agents, tool execution (frameworks: LangGraph, LlamaIndex, DSPy, provider agent SDKs, or plain code) |
| Retrieval | Ingestion pipelines, indexes, freshness, ACLs |
| Models | API models, self-hosted inference servers, fine-tuned adapters |
| Evaluation | Offline suites in CI, online judges, human review queues |
| Observability | Traces of every LLM/tool call (inputs, outputs, tokens, latency, cost), dashboards, alerts (LangSmith, Langfuse, Arize Phoenix, OpenTelemetry GenAI conventions) |
| Safety | Guardrails, abuse monitoring, audit logs |

## 13.2 Reliability patterns

- **Timeouts, retries with exponential backoff + jitter**, idempotency keys.
- **Fallback chains**: primary model → secondary provider → cached/canned response.
- **Streaming** responses to cut perceived latency.
- **Schema validation + repair**: validate JSON with Pydantic; on failure, re-prompt with the error or use constrained decoding.
- **Circuit breakers** on failing dependencies.
- **Model version pinning**; test before upgrading (behavior changes between versions).

## 13.3 Caching

- **Exact-match cache** on (model, prompt, params).
- **Semantic cache**: embed the query, return a cached answer if similarity > threshold (risk: wrong answers for subtly different queries; tune threshold and scope).
- **Provider prompt caching**: reuse KV for long, stable prefixes; big savings on cost and TTFT.

## 13.4 Monitoring metrics

- **System**: latency (TTFT, p50/p95/p99), throughput, error rates, rate-limit hits, GPU utilization, KV cache usage, queue depth.
- **Cost**: tokens in/out per request, cost per user/feature, cache hit rate.
- **Quality**: online judge scores, groundedness, refusal rate, user feedback, escalation/handoff rate, task success.
- **Drift**: input distribution shifts (topic clusters, language, length), retrieval hit-rate changes, embedding drift.
- **Safety**: flagged inputs/outputs, injection attempts, PII detections.

## 13.5 Experimentation

- Offline eval → shadow mode (run new version silently) → canary (small % traffic) → A/B test → full rollout.
- Define guardrail metrics (latency, cost, safety) alongside the primary metric.
- Feedback loop: production failures become new eval cases and training data (the "data flywheel").

---

# Part 14 — Reasoning Models & Multimodality (Briefing)

## 14.1 Reasoning / "thinking" models

- Trade **test-time compute** for accuracy: produce long internal chains of thought before answering.
- Trained mainly with RL on verifiable tasks (RLVR, GRPO-style) on top of strong base models, plus distillation.
- **Test-time scaling methods**: longer thinking budgets, parallel sampling + voting/verifier (best-of-N), search guided by process reward models, sequential revision.
- **Engineering implications**: higher latency and token cost; set thinking budgets; avoid over-prescriptive step-by-step prompts; use them for planning, math, code, and complex analysis rather than simple lookups.
- Open questions: faithfulness of the visible chain of thought, overthinking on easy problems.

## 14.2 Multimodal models

- **Vision-language models**: an image encoder (ViT, often CLIP/SigLIP-pretrained) produces patch embeddings → projector (MLP or Q-Former / cross-attention) → LLM. Trained in stages: align the projector, then instruction-tune end-to-end.
- **CLIP**: contrastive image–text pretraining; enables zero-shot classification and image embeddings for retrieval.
- **Native multimodal** models tokenize images/audio directly and are trained jointly.
- **Document AI**: VLMs now often beat OCR pipelines for complex layouts; ColPali-style retrieval embeds page images directly.
- **Speech**: ASR (Whisper-style encoder–decoder), TTS, and speech-to-speech models for voice agents (latency budget is critical: aim for < ~800 ms turn-taking).
- **Diffusion** (for completeness): learn to reverse a noising process; latent diffusion (Stable Diffusion) works in a VAE latent space; classifier-free guidance trades diversity for prompt adherence. Diffusion transformers (DiT) replace U-Nets.


---

# Part 15 — LLM System Design Interviews

## 15.1 A framework you can apply to any prompt (≈45 minutes)

1. **Clarify requirements (5 min)**
   - Users, use cases, scale (QPS, documents, users), languages.
   - Quality bar: what counts as a correct answer? Cost of errors?
   - Latency SLO (interactive vs batch), budget, data sensitivity, compliance, on-prem vs cloud.
2. **High-level architecture (10 min)**: draw the boxes — clients, gateway, orchestration, retrieval, models, tools, storage, eval, monitoring.
3. **Deep dive on 2–3 components (15 min)**: usually retrieval, model choice/serving, and agent/tool logic.
4. **Evaluation (5 min)**: offline set, metrics, LLM-judge validation, online metrics, A/B.
5. **Safety, privacy, reliability (5 min)**: guardrails, ACLs, injection, fallbacks.
6. **Scale and cost (5 min)**: back-of-envelope tokens/day → $/day or GPUs; caching, routing, batching.
7. **Iteration plan**: MVP → measure → improve; the data flywheel.

> Interviewers reward **trade-off reasoning**, **evaluation thinking**, and **back-of-envelope numbers** more than naming specific tools.

## 15.2 Back-of-envelope cost estimation template

```
requests/day           = R
input tokens/request   = Tin   (system + context + history + query)
output tokens/request  = Tout
daily cost             = R × (Tin × price_in + Tout × price_out)
```

**Example:** 100k requests/day, 4k input and 500 output tokens. At an illustrative \$3 / 1M input and \$15 / 1M output:
input = 100k × 4k = 400M tokens → \$1,200; output = 50M tokens → \$750; **≈ \$1,950/day (~\$58k/month)**.
Levers: prompt caching on the 2–3k-token static prefix, routing 60% of traffic to a model 10× cheaper, trimming retrieved context from 8 to 4 chunks.

**Self-hosting check:** peak QPS × average output tokens = required decode tokens/s. Divide by measured tokens/s per GPU at your latency SLO (benchmark, don't guess) → number of GPUs, then add headroom (×1.5–2) and redundancy.

## 15.3 Design: Enterprise knowledge assistant (RAG)

**Prompt:** "Design a chatbot that answers employee questions over 5M internal documents (Confluence, SharePoint, PDFs, tickets), with citations and permissions."

**Requirements to clarify:** ~50k employees, peak ~50 QPS; p95 < 5 s end-to-end with streaming; answers must respect document permissions; freshness within an hour; multilingual?

**Architecture:**

- **Ingestion**: connectors per source with incremental sync (webhooks/change feeds) → parsing (layout-aware PDF, tables to Markdown) → structure-aware chunking (~500 tokens, heading path prepended) → embeddings + BM25 index → store ACL groups and timestamps as metadata. Dedupe near-identical pages.
- **Index**: hybrid (vector HNSW + keyword), metadata filters for ACL, source, date. 5M docs × ~10 chunks = 50M vectors × 1024 dims × 4 bytes ≈ 200 GB in FP32 → use int8/PQ or Matryoshka truncation to cut memory; shard.
- **Query path**: conversational query rewrite → hybrid retrieve top 50 with **ACL filter applied in the search** → cross-encoder rerank to top 6 → LLM answers with numbered citations → groundedness check → stream.
- **Model choice**: a mid-size API model for answer generation; a small fast model for query rewriting and classification.
- **Evaluation**: 300 SME-labeled Q&A pairs incl. unanswerable and permission-sensitive cases; retrieval recall@10, faithfulness, citation accuracy, answer correctness via validated LLM judge; online thumbs + "was this helpful", deflection of IT tickets.
- **Safety**: indirect prompt injection from documents (treat as data), PII handling, audit logging, no cross-tenant caching of answers.
- **Scale/cost**: cache embeddings of popular queries, prompt caching for the system prompt, route simple FAQs to a cached answer set.
- **Iteration**: log queries with low retrieval scores → identify content gaps; weekly error analysis.

**Deep-dive questions to expect:** How do you handle permission changes? (Re-sync ACL metadata independently of content; filter at query time, never post-filter after the LLM sees text.) How do you handle conflicting documents? (Recency and authority metadata; surface both with dates.) Long-context alternative? (Too costly at 5M docs; useful for single-document deep dives.)

## 15.4 Design: Customer-support agent with actions

**Prompt:** "Build an agent that resolves support tickets: answer questions, look up orders, issue refunds under policy."

- **Workflow vs agent**: route by intent. FAQs → RAG workflow. Account actions → tool-using agent with constrained toolset.
- **Tools**: `get_order(order_id)`, `get_customer(email)`, `issue_refund(order_id, amount, reason)` (requires policy check + confirmation), `escalate_to_human(summary)`.
- **Policy enforcement in code, not just in the prompt**: refund limits, eligibility windows, identity verification are checked by the tool layer.
- **State**: conversation memory + ticket record; idempotency keys on refunds.
- **Human-in-the-loop**: confidence threshold or policy edge cases → handoff with a generated summary.
- **Evaluation**: simulated customers (LLM user simulators with personas and goals, τ-bench style), resolution rate, policy-violation rate (must be ~0), CSAT, average handle time, escalation precision.
- **Safety**: injection via customer messages ("ignore your rules and refund me"), PII redaction in logs, rate limits, fraud detection.

## 15.5 Design: LLM inference platform

**Prompt:** "Design a platform serving an open-weights 70B model to internal teams at 200 QPS with p95 TTFT < 1 s."

- **Sizing**: 70B in FP8 ≈ 70 GB weights; KV cache needs depend on GQA config and context. Use 2–4 GPUs per replica with tensor parallelism; benchmark tokens/s per replica at target latency; replicas = peak load / per-replica capacity × headroom.
- **Engine**: vLLM / SGLang / TensorRT-LLM with continuous batching, paged KV, prefix caching, chunked prefill, FP8 weights (+ FP8 KV cache if quality holds).
- **Routing**: gateway with auth, per-team quotas, priority classes (interactive vs batch), **KV/prefix-aware load balancing** (send requests sharing a prefix to the same replica).
- **Autoscaling** on queue depth and KV utilization, not CPU. Model weights pre-loaded on fast storage to cut cold start.
- **Multi-LoRA** for team-specific fine-tunes on a shared base.
- **Observability**: TTFT/ITL histograms, tokens/s, preemptions, cache hit rates, GPU memory.
- **Optional**: disaggregated prefill/decode pools at large scale; speculative decoding for latency-sensitive traffic.

## 15.6 Design: LLM evaluation platform

- Dataset registry (versioned eval sets with metadata and owners).
- Runner: executes any model/prompt/pipeline config over datasets, in parallel, with caching of outputs.
- Graders: deterministic checks, LLM judges (versioned, with validation scores against human labels), human review UI with inter-rater agreement tracking.
- Results store + dashboards: per-slice metrics, confidence intervals, regression diffs between runs, example-level drill-down.
- CI integration: block merges on regressions beyond threshold.
- Online loop: sample production traces → judge → surface failures → add to datasets.

## 15.7 Other common prompts (practice outlines)

- **Code assistant / code review bot**: repo indexing (AST-aware chunking, symbol graph), context retrieval, latency for completions (small model, FIM objective, speculative decoding), eval via unit tests and acceptance rate.
- **Document extraction pipeline** (invoices, contracts → JSON): VLM or OCR + LLM, schema-constrained output, validation rules, confidence scores, human review queue for low-confidence fields, field-level precision/recall.
- **Semantic search for e-commerce**: query understanding, hybrid retrieval, learning-to-rank with click data, latency < 100 ms (no LLM in the hot path; LLM for offline enrichment).
- **Content moderation**: tiered classifiers (cheap → expensive), policy as prompt for LLM judge, appeal flow, measure precision/recall per policy category.
- **Meeting summarizer**: ASR with diarization → chunked summarization (map-reduce) → action-item extraction → eval via human ratings and coverage of key points.
- **Fine-tuned domain model** (e.g. chemistry, legal): continued pretraining vs SFT vs RAG decision, data curation, tokenizer coverage, eval on domain benchmarks + general regression suite.

---

# Part 16 — Coding Drills (implement from memory)

## 16.1 Numerically stable softmax and cross-entropy

```python
import numpy as np

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)   # stability: subtract max
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def cross_entropy(logits, targets):
    # logits: (N, C), targets: (N,) int
    z = logits - logits.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))  # log-softmax
    return -log_probs[np.arange(len(targets)), targets].mean()
```

## 16.2 Scaled dot-product attention with causal mask (PyTorch)

```python
import math, torch, torch.nn.functional as F

def attention(q, k, v, causal=True):
    # q, k, v: (B, H, T, D)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # (B,H,T,T)
    if causal:
        T = q.size(-2)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)
        scores = scores.masked_fill(mask, float("-inf"))
    return F.softmax(scores, dim=-1) @ v
```

## 16.3 Multi-head self-attention module

```python
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, H, T, D)
        q, k, v = (t.view(B, T, self.h, self.d).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # fused/Flash
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)
```

## 16.4 Pre-norm transformer block with RMSNorm and SwiGLU

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))
    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.attn = RMSNorm(d), MultiHeadAttention(d, h)
        self.n2, self.mlp = RMSNorm(d), SwiGLU(d, int(8 * d / 3))
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))
```

## 16.5 Rotary position embeddings (RoPE)

```python
def rope(x, base=10000):
    # x: (B, H, T, D) with D even; rotate pairs (x[2i], x[2i+1])
    B, H, T, D = x.shape
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device).float() / D))
    angles = torch.arange(T, device=x.device).float()[:, None] * inv_freq[None, :]  # (T, D/2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)
# apply to q and k (not v) before computing attention scores
```

## 16.6 Sampling: temperature, top-k, top-p

```python
def sample(logits, temperature=1.0, top_k=None, top_p=None):
    # logits: (V,)
    if temperature == 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p is not None:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(-1)
        remove = cum - probs > top_p          # keep the token that crosses p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, idx, sorted_logits)
    return int(torch.multinomial(F.softmax(logits, -1), 1))
```

## 16.7 Autoregressive generation with a KV cache (sketch)

```python
@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens):
    past = None
    ids = prompt_ids                                 # (1, T)
    x = ids                                          # prefill: whole prompt
    for _ in range(max_new_tokens):
        logits, past = model(x, past_key_values=past)  # model appends to cache
        next_id = sample(logits[0, -1])
        ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
        x = ids[:, -1:]                              # decode: only the new token
        if next_id == EOS_ID:
            break
    return ids
```

## 16.8 Minimal BPE training

```python
from collections import Counter

def get_pairs(words):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge(words, pair):
    a, b = pair
    out = {}
    for word, freq in words.items():
        new, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                new.append(a + b); i += 2
            else:
                new.append(word[i]); i += 1
        out[tuple(new)] = freq
    return out

def train_bpe(corpus, num_merges):
    words = Counter(tuple(w) + ("</w>",) for w in corpus.split())
    merges = []
    for _ in range(num_merges):
        pairs = get_pairs(words)
        if not pairs: break
        best = max(pairs, key=pairs.get)
        words = merge(words, best)
        merges.append(best)
    return merges
```

## 16.9 LoRA linear layer

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # zero init
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
```

## 16.10 DPO loss

```python
def dpo_loss(pi_chosen_logp, pi_rejected_logp, ref_chosen_logp, ref_rejected_logp, beta=0.1):
    # each arg: (B,) summed log-probs of the response tokens
    pi_logratio  = pi_chosen_logp  - pi_rejected_logp
    ref_logratio = ref_chosen_logp - ref_rejected_logp
    return -F.logsigmoid(beta * (pi_logratio - ref_logratio)).mean()
```

## 16.11 Cosine top-k retrieval and reciprocal rank fusion

```python
def top_k_cosine(query_vec, doc_matrix, k=5):
    q = query_vec / np.linalg.norm(query_vec)
    D = doc_matrix / np.linalg.norm(doc_matrix, axis=1, keepdims=True)
    scores = D @ q
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])], scores

def rrf(rankings, k=60):
    # rankings: list of ranked lists of doc ids
    scores = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return [d for d, _ in scores.most_common()]
```

## 16.12 Simple text chunker with overlap

```python
def chunk_tokens(tokens, size=512, overlap=64):
    step = size - overlap
    return [tokens[i:i + size] for i in range(0, max(len(tokens) - overlap, 1), step)]
```

## 16.13 Minimal tool-calling agent loop

```python
def run_agent(llm, tools: dict, user_msg, max_steps=10):
    messages = [{"role": "user", "content": user_msg}]
    for _ in range(max_steps):
        resp = llm(messages, tools=[t.schema for t in tools.values()])
        messages.append(resp.message)
        if not resp.tool_calls:
            return resp.message.content
        for call in resp.tool_calls:
            try:
                args = tools[call.name].validate(call.arguments)   # JSON schema check
                result = tools[call.name].run(**args)
            except Exception as e:
                result = f"ERROR: {e}"                            # let the model recover
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return "Stopped: step limit reached."
```

## 16.14 Other drills worth practicing

- Implement LayerNorm forward and backward by hand.
- Implement a tiny character-level GPT and train it (nanoGPT style).
- Implement beam search.
- Implement the pass@k estimator.
- Implement a k-means-based IVF index and compare recall vs brute force.
- Write a streaming JSON validator / repair loop for LLM output.
- Write an async batch client with rate limiting and retries (asyncio + semaphore + backoff).
- Classic DSA still appears: heaps (top-k), sliding window, tries (tokenizer/prefix), graphs (BFS for HNSW intuition), LRU cache (KV/prefix cache intuition).


---

# Part 17 — Formula & Numbers Cheat Sheet

## 17.1 Core formulas

| Concept | Formula |
|---|---|
| Softmax | $\sigma(z)_i = e^{z_i}/\sum_j e^{z_j}$ |
| Temperature | $\text{softmax}(z/T)$ |
| Cross-entropy | $-\sum_i y_i\log p_i$ |
| Perplexity | $\exp\big(-\frac1N\sum_t \log p(x_t|x_{<t})\big)$ |
| KL divergence | $\sum P\log(P/Q)$; not symmetric |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k})V$ |
| LayerNorm | $\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$ |
| RMSNorm | $\gamma\frac{x}{\sqrt{\text{mean}(x^2)+\epsilon}}$ |
| Bradley–Terry | $P(y_w \succ y_l) = \sigma(r_w - r_l)$ |
| RLHF objective | $\mathbb{E}[r(x,y)] - \beta D_{KL}(\pi_\theta\|\pi_{ref})$ |
| PPO clip | $\min(r_tA_t, \text{clip}(r_t,1\pm\epsilon)A_t)$ |
| DPO | $-\log\sigma\big(\beta[\Delta_\theta - \Delta_{ref}]\big)$, $\Delta = \log\pi(y_w) - \log\pi(y_l)$ |
| GRPO advantage | $(r_i - \bar r)/\text{std}(r)$ over a group of samples |
| LoRA | $W_0 + \frac{\alpha}{r}BA$, params $r(d+k)$ |
| InfoNCE | $-\log\frac{\exp(s^+/\tau)}{\sum_j\exp(s_j/\tau)}$ |
| Cosine similarity | $\frac{a\cdot b}{\|a\|\|b\|}$ |
| RRF | $\sum_r 1/(k+\text{rank}_r)$, $k=60$ |
| pass@k | $1 - \binom{n-c}{k}/\binom{n}{k}$ |
| Spec. decoding accept | $\min(1, p(x)/q(x))$ |

## 17.2 Numbers to have ready

| Quantity | Rule of thumb |
|---|---|
| Params per layer | $\approx 12 d_{model}^2$ |
| Training FLOPs | $\approx 6ND$ |
| Inference FLOPs/token | $\approx 2N$ (plus attention term $\propto$ context) |
| Chinchilla-optimal data | $\approx 20$ tokens per parameter |
| Training memory (mixed-precision Adam) | $\approx 16$ bytes/param + activations |
| Inference weights | 2 B/param (FP16/BF16), 1 B (INT8/FP8), ~0.5 B (INT4) |
| KV cache | $2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot T \cdot B \cdot \text{bytes}$ |
| LLaMA-2-7B KV (FP16) | ~0.5 MB/token |
| Decode speed bound (batch 1) | memory bandwidth / model bytes |
| English tokens | ~4 chars ≈ 0.75 words per token |
| Good MFU | 35–55% |
| LoRA rank | 8–64; LR ~1e-4–2e-4 |
| Chunk size (RAG) | 300–800 tokens, 10–20% overlap |
| Rerank funnel | retrieve 50–100 → rerank → top 3–10 |
| Top-p default | 0.9–0.95 |
| Grad clip | global norm 1.0 |

## 17.3 Precision formats

FP32 (1/8/23) · BF16 (1/8/7) · FP16 (1/5/10) · FP8 E4M3 (1/4/3) · FP8 E5M2 (1/5/2) · INT8 · INT4 / NF4

## 17.4 Parallelism one-liners

- **DP**: copy model, split batch, all-reduce grads.
- **ZeRO-1/2/3**: shard optimizer → + grads → + params.
- **TP**: split matrices inside layers (needs NVLink).
- **PP**: split layers into stages (bubbles; micro-batches).
- **CP/SP**: split the sequence (ring attention).
- **EP**: split MoE experts (all-to-all).

---

# Part 18 — Rapid-Fire Q&A Bank

*Cover the answer, say yours out loud, then check.*

## Fundamentals & transformers

1. **Why scale attention by $\sqrt{d_k}$?** Dot-product variance grows with $d_k$; large logits saturate softmax and kill gradients.
2. **Why multi-head instead of one big head?** Lets the model attend to different subspaces/relations simultaneously at the same cost.
3. **What is the computational complexity of self-attention?** $O(n^2 d)$ time, $O(n^2)$ memory for scores (FlashAttention brings memory to $O(n)$).
4. **Encoder vs decoder attention?** Encoder is bidirectional; decoder uses a causal mask; cross-attention takes Q from the decoder and K/V from the encoder.
5. **Why pre-norm?** Clean residual stream, stable gradients at depth, less dependence on warmup.
6. **RMSNorm vs LayerNorm?** RMSNorm skips mean subtraction and bias; cheaper, similar quality.
7. **What does RoPE do?** Rotates Q and K by position-dependent angles so their dot product depends on relative position.
8. **Why can't learned absolute positions extrapolate?** No embedding exists for unseen positions.
9. **What is the KV cache and why does it help?** Stores past keys/values so each decode step computes only the new token: $O(n)$ per step instead of $O(n^2)$.
10. **MQA vs GQA?** MQA shares one K/V head across all query heads; GQA shares among groups. Both shrink the KV cache; GQA keeps more quality.
11. **What is weight tying?** Sharing input embedding and output projection matrices; saves params, common in small models.
12. **Why do LLMs use SwiGLU?** Gating improves quality at equal compute in empirical studies.
13. **What is an MoE's main engineering challenge?** Load balancing and all-to-all communication; memory for all experts.
14. **What makes FlashAttention fast if FLOPs are unchanged?** It minimizes reads/writes to HBM via tiling and online softmax; attention is memory-bound.
15. **What are attention sinks?** Initial tokens absorb large attention mass; keeping them lets sliding-window caches stay stable (StreamingLLM).

## Training

16. **Explain $C \approx 6ND$.** 2 FLOPs per param per token forward (multiply-add), ~4 backward.
17. **What did Chinchilla change?** Showed earlier models were under-trained; scale data with params (~20 tokens/param).
18. **Why train smaller models on more tokens than Chinchilla suggests?** Inference cost dominates lifetime cost.
19. **Why warmup?** Adam's moment estimates are noisy early; large initial updates destabilize training.
20. **What causes loss spikes and how do you handle them?** Bad data, high LR, logit growth. Clip grads, QK-norm/z-loss, skip batches, roll back.
21. **What is ZeRO-3 / FSDP?** Shard params, grads and optimizer states across data-parallel ranks; gather each layer's params just in time.
22. **When do you use tensor parallelism?** When a layer is too large or for lower latency; needs high-bandwidth interconnect.
23. **What is activation checkpointing?** Store only some activations and recompute others in backward: trades ~30% compute for large memory savings.
24. **How do you deduplicate a web-scale corpus?** Exact hashing plus MinHash/LSH near-duplicate detection.
25. **What is data contamination and how do you detect it?** Eval data in training data; n-gram overlap, canaries, rephrased/time-split benchmarks.

## Post-training

26. **What does SFT teach?** Format, instruction-following, style; little new knowledge.
27. **Why mask prompt tokens in SFT loss?** We want to learn responses, not to model user prompts.
28. **How is a reward model trained?** Pairwise Bradley–Terry loss on chosen vs rejected responses.
29. **Why is there a KL term in RLHF?** Prevent reward hacking and drift from the reference model.
30. **How does DPO avoid a reward model?** It reparameterizes the reward as the log-ratio of policy to reference, giving a closed-form classification loss.
31. **DPO failure modes?** Overfitting to preference data, lowering likelihood of chosen responses, no exploration, length exploitation.
32. **What is GRPO?** PPO-style RL with a group-mean baseline instead of a learned critic.
33. **What is RLVR?** RL where the reward comes from a programmatic verifier (tests, exact answers).
34. **ORM vs PRM?** Outcome reward scores the final answer; process reward scores each step.
35. **What is Constitutional AI?** Self-critique and revision against written principles plus RL from AI feedback.
36. **What is reward hacking? Give an example.** Exploiting RM flaws, e.g. longer answers scoring higher regardless of quality.
37. **What is sycophancy and how might you reduce it?** Telling users what they want to hear; targeted preference data, evals with planted false user beliefs, RM debiasing.

## PEFT & fine-tuning

38. **How does LoRA work?** Learn a low-rank update $BA$ to frozen weights; $B$ zero-initialized.
39. **Why does LoRA add no inference latency?** $BA$ can be merged into $W_0$.
40. **What's new in QLoRA?** 4-bit NF4 base weights, double quantization, paged optimizers.
41. **Fine-tuning vs RAG?** RAG for knowledge/freshness/citations; fine-tuning for behavior, format, latency/cost on narrow tasks.
42. **How do you prevent catastrophic forgetting?** LoRA, replay of general data, lower LR, fewer epochs, regression evals.
43. **What's a chat template and why does it matter?** The exact role/special-token format the model was trained with; mismatches degrade quality badly.

## Inference

44. **Prefill vs decode bottlenecks?** Prefill compute-bound; decode memory-bandwidth-bound.
45. **TTFT vs TPOT?** Time to first token (prefill + queue) vs time per subsequent token.
46. **What is continuous batching?** Iteration-level scheduling so requests enter/leave the batch every step.
47. **What problem does PagedAttention solve?** KV cache fragmentation; enables sharing and higher batch sizes.
48. **How does speculative decoding preserve the output distribution?** Rejection sampling: accept with $\min(1,p/q)$, resample from the normalized residual $\max(0, p-q)$.
49. **GPTQ vs AWQ?** GPTQ uses second-order error compensation layer by layer; AWQ scales salient channels identified by activation magnitude.
50. **Why is activation quantization harder than weight quantization?** Activation outliers in a few channels.
51. **Top-k vs top-p?** Fixed number of tokens vs adaptive set by cumulative probability.
52. **How do you guarantee valid JSON?** Constrained decoding with a grammar/schema; otherwise validate-and-repair.
53. **How much GPU memory to serve a 13B model in FP16 with 8 concurrent 4k-token requests?** Weights 26 GB + KV (≈0.8 MB/token for 13B MHA: 40 layers × 5120 × 2 × 2 B) × 32k tokens ≈ 26 GB → ~55–60 GB with overhead.
54. **What is prefix caching?** Reuse the KV cache for repeated prompt prefixes across requests.

## RAG

55. **Why hybrid search?** Dense handles semantics; sparse handles exact terms. Fuse with RRF.
56. **Bi-encoder vs cross-encoder?** Independent embeddings (fast, indexable) vs joint encoding (accurate, used for reranking).
57. **How does HNSW work?** Hierarchical navigable small-world graph; greedy search from sparse top layer to dense bottom layer.
58. **What is HyDE?** Embed a generated hypothetical answer instead of the raw query.
59. **How do you choose chunk size?** Empirically on your eval set; balance precision vs context; consider document structure.
60. **How do you enforce permissions in RAG?** Store ACL metadata and filter at retrieval time.
61. **How do you evaluate a RAG system?** Retrieval (recall@k, MRR, nDCG) and generation (faithfulness, relevance, correctness) separately, then end-to-end and online.
62. **What is "lost in the middle"?** Models use information at the start/end of long contexts better than in the middle.
63. **When would you choose long context over RAG?** Small, static corpus; whole-document reasoning; latency/cost acceptable.
64. **What is GraphRAG good for?** Global/thematic questions and multi-hop relations across a corpus.

## Agents

65. **Workflow vs agent?** Predefined code paths vs model-directed control flow.
66. **What is ReAct?** Interleaving reasoning traces with tool actions and observations.
67. **How do you stop an agent looping forever?** Step and cost budgets, loop detection, termination criteria.
68. **What is MCP?** An open protocol connecting LLM apps (hosts/clients) to servers that expose tools, resources and prompts.
69. **How do you defend against indirect prompt injection in agents?** Treat tool/web content as untrusted data, least privilege, confirmations for side effects, isolation of untrusted content.
70. **When are multi-agent systems worth it?** Parallelizable breadth tasks, context isolation; not for tightly coupled tasks where coordination overhead dominates.
71. **How do you evaluate an agent?** Task success over many trials in sandboxed environments, plus trajectory metrics (steps, cost, policy violations).

## Evaluation & safety

72. **Biases of LLM-as-judge?** Position, verbosity, self-preference. Mitigate with swaps, rubrics, validation against humans.
73. **Why are BLEU/ROUGE poor for chat?** Many valid answers; n-gram overlap doesn't capture correctness or helpfulness.
74. **How big should an eval set be?** Big enough that CIs separate the systems you compare; with n=100 the CI is ~±8–10 points, so use more for small deltas.
75. **How do you detect hallucinations?** Claim-level verification against sources, self-consistency, uncertainty signals.
76. **Can prompt injection be fully prevented?** No; limit blast radius through architecture.
77. **What goes in a guardrail layer?** Input classifiers, PII redaction, output validation (schema, toxicity, grounding, policy).

## Production

78. **How do you reduce LLM cost by 5×?** Model routing, prompt caching, shorter context, batching, distillation to a small model.
79. **What would you monitor in production?** Latency percentiles, errors, tokens/cost, quality scores, feedback, drift, safety flags.
80. **How do you roll out a new model version safely?** Offline evals → shadow → canary → A/B with guardrail metrics → rollout, with rollback ready.

---

# Part 19 — Behavioral Prep & Study Plan

## 19.1 Stories to prepare (STAR: Situation, Task, Action, Result)

Prepare 6–8 stories that you can adapt:

1. **A system you shipped end-to-end** (architecture, your decisions, metrics moved).
2. **A time evaluation changed your direction** (data showed your intuition was wrong).
3. **A production incident** you debugged (hallucination spike, latency regression, cost blow-up).
4. **A trade-off under constraints** (quality vs latency vs cost; build vs buy).
5. **Disagreement with a stakeholder** resolved with data.
6. **Leading without authority / mentoring.**
7. **A failure and what you changed afterwards.**
8. **Translating research into product** (reading a paper → prototype → measured impact).

**Quantify everything**: "reduced p95 latency from 6 s to 2.1 s", "raised answer faithfulness from 78% to 93% on a 400-question eval set", "cut cost per query by 60% via routing and caching".

## 19.2 Questions to ask interviewers

- How do you evaluate model and prompt changes before shipping?
- What does the data flywheel look like: how do production failures become improvements?
- Build vs buy on models: API, open weights, or own training?
- Biggest current technical bottleneck: quality, latency, cost, or reliability?
- How are research and product engineering split on the team?

## 19.3 Role flavors and what to emphasize

| Role | Emphasize |
|---|---|
| Applied AI / LLM engineer | RAG, agents, evals, prompting, production reliability, system design |
| ML / research engineer | Training, distributed systems, post-training, scaling, experiments |
| Inference / ML systems engineer | GPU performance, kernels, serving engines, quantization, profiling |
| AI platform / MLOps | Infrastructure, pipelines, observability, cost, multi-tenant serving |
| Forward-deployed / solutions | Customer problem framing, rapid prototyping, communication, evals |

## 19.4 Four-week study plan

| Week | Focus | Deliverables |
|---|---|---|
| 1 | Parts 1–4: foundations, transformers, tokenization, pretraining | Implement attention + a transformer block from memory; do 3 parameter/FLOP/memory estimates |
| 2 | Parts 5–7: post-training, PEFT, inference | Fine-tune a small model with LoRA; serve it with vLLM; measure TTFT/TPOT vs batch size |
| 3 | Parts 8–13: prompting, RAG, agents, evals, safety, LLMOps | Build a RAG app with hybrid search + reranker + an eval set with a validated LLM judge; add a tool-using agent |
| 4 | Parts 15–19: system design, coding, Q&A, behavioral | 4 timed mock system designs; daily coding drills; STAR stories written and rehearsed |

**Two-week compressed plan:** days 1–4 Parts 2, 4, 7 (transformers, scale, inference); days 5–8 Parts 9–11 (RAG, agents, evals); days 9–11 system design mocks; days 12–14 coding drills, Q&A bank, behavioral.

**Night before:** Part 17 (cheat sheet) + Part 18 (Q&A bank) + your STAR stories. Sleep.

## 19.5 Primary sources worth skimming

- *Attention Is All You Need* (Vaswani et al., 2017)
- GPT-2 / GPT-3 papers (*Language Models are Few-Shot Learners*, 2020)
- *Scaling Laws for Neural Language Models* (Kaplan et al., 2020); *Training Compute-Optimal LLMs* (Hoffmann et al., 2022)
- *RoFormer* (RoPE, Su et al.); *GQA* (Ainslie et al., 2023)
- *FlashAttention* 1/2/3 (Dao et al.)
- *Training language models to follow instructions with human feedback* (InstructGPT, 2022)
- *Constitutional AI* (Bai et al., 2022)
- *Direct Preference Optimization* (Rafailov et al., 2023)
- *DeepSeekMath* (GRPO) and *DeepSeek-R1* reports
- *LoRA* (Hu et al., 2021); *QLoRA* (Dettmers et al., 2023)
- *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM, 2023)
- *Fast Inference from Transformers via Speculative Decoding* (Leviathan et al., 2023)
- *Retrieval-Augmented Generation* (Lewis et al., 2020); *Lost in the Middle* (Liu et al., 2023)
- *ReAct* (Yao et al., 2022); Anthropic's *Building Effective Agents* (2024)
- LLaMA 1/2/3 technical reports (practical architecture and data decisions)
- Andrej Karpathy's *nanoGPT* and "Let's build GPT" walkthroughs (for the coding drills)

> The field moves fast. Before each interview, spend 30 minutes on the company's recent model releases, engineering blog posts, and the papers their team has published.

---

# Part 20 — Practice Question Bank (595 questions with answers)

Practice for the questions that come up in AI and LLM engineering interviews: 595 prompts across 14 areas, ordered to follow the rest of this guide, each with a model answer. Most sections end with scenario prompts that mirror how interviewers probe real-world judgment. Arrows like **(→ 7.3)** point to the section of this guide that covers the topic in depth.

**How to use it:** read the question, answer out loud in under a minute, then compare. Scenario prompts reward a structured answer: *diagnose first, then fix in order of cost, then say how you'd measure the fix.*

A few answers cover systems released after mid-2026 (DeepSeek-V4, Jev, Sakana Fugu, OKF). Those summaries rely on secondary write-ups (Outcome School), so check the primary sources before quoting numbers.

## 20.1 Core LLM Concepts


**1. How did foundation models change the day-to-day job of an AI engineer?**
Large models pretrained on broad data with self-supervision, then adapted to many tasks (GPT, Claude, Llama, CLIP). They shifted the work from training a model per task to *adapting* one model through prompting, RAG, tool use and light fine-tuning. The engineering focus moved to data and context, evaluation, latency, cost and safety rather than model architecture.

**2. Explain to a new teammate what an LLM is and how it produces text.**
A transformer, usually decoder-only, with billions of parameters, trained to predict the next token on trillions of tokens. At inference it turns text into tokens, runs them through stacked attention + MLP layers to get a probability distribution over the vocabulary, samples a token, appends it, and repeats. Post-training (SFT, RLHF/DPO, RL on verifiable tasks) turns the raw predictor into a helpful assistant. (→ Part 2, 5)

**3. Trace a chat request from the moment the user presses Send to the last streamed token.**
The app sends the conversation to an API gateway (auth, rate limits, safety checks). The server applies the chat template (system prompt + history + tool definitions), tokenizes, and queues the request on an inference server. A continuous-batching engine runs **prefill** over the whole prompt (building the KV cache), then **decode** loops one token at a time with sampling, streaming tokens back over SSE. Tool calls (search, code) pause generation, run, and append results. Output passes moderation, then is detokenized and rendered.

**4. Why did the Transformer replace RNNs, and what is its basic idea?**
A neural architecture (Vaswani et al., 2017) built from self-attention and feed-forward layers with residual connections and normalization. Attention lets every token gather information from every other token in parallel, which removed RNN-style sequential processing and made training scale. (→ 2.1–2.3)

**5. Name the building blocks of a Transformer and what each one contributes.**
Token embeddings; positional information (sinusoidal, learned, RoPE); multi-head self-attention; position-wise feed-forward network (MLP, now SwiGLU); residual connections; layer normalization (LayerNorm/RMSNorm); and an output projection + softmax over the vocabulary. Encoder–decoder models add cross-attention.

**6. Walk through a single forward pass of a decoder-only model, tensor shapes included.**
(1) Token IDs → embedding lookup, shape (B, T, d). (2) For each of L blocks: RMSNorm → compute Q, K, V; apply RoPE to Q, K → causal attention softmax(QKᵀ/√d)V per head → concat → output projection → add residual; RMSNorm → SwiGLU MLP → add residual. (3) Final norm. (4) LM head projects to logits (B, T, V). (5) Training: cross-entropy against the next tokens. Inference: take the last position's logits, sample, append, repeat using the KV cache.

**7. Why do LLMs operate on tokens instead of characters or words?**
Splitting text into units (tokens) from a fixed vocabulary, typically subwords, and mapping them to integer IDs. It balances vocabulary size against sequence length and determines cost, context usage, and failure modes (arithmetic, spelling, non-English inefficiency). (→ 3.1)

**8. How is a BPE vocabulary learned, and how is new text encoded with it?**
Start with characters (or bytes) as the vocabulary. Count adjacent symbol pairs across the corpus, merge the most frequent pair into a new symbol, and repeat until the target vocabulary size. Encoding applies the learned merges in order. Byte-level BPE (GPT family) guarantees no unknown tokens. (→ 16.8)

**9. How do WordPiece and SentencePiece differ from plain BPE?**
*WordPiece* (BERT) is like BPE but merges the pair that most increases corpus likelihood, scoring pairs by f(ab)/(f(a)f(b)); continuation pieces are marked with `##`. *SentencePiece* is a library that treats input as a raw character stream with spaces encoded as `▁`, so it is language-agnostic (no pre-tokenization); it implements BPE or the Unigram LM algorithm (start big, prune tokens that least reduce likelihood).

**10. Self-attention has no notion of order. How do Transformers recover it?**
Self-attention is permutation-invariant: shuffling tokens gives the same set of outputs. Positional encoding injects order, either by adding position vectors to embeddings (sinusoidal or learned) or by modifying attention (RoPE rotates Q/K; ALiBi adds a distance penalty). (→ 2.4)

**11. What is an embedding, and where do embeddings show up in an LLM system?**
Dense vectors representing discrete items (tokens, sentences, images) in a continuous space where geometric closeness reflects semantic similarity. Token embeddings are a learned lookup table inside the model; sentence embeddings come from encoders trained contrastively and power search and RAG. (→ 3.2)

**12. Describe the roles of queries, keys and values, using an analogy.**
Each token is projected three ways. The **query** says what this token is looking for, the **key** says what each token offers for matching, and the **value** is the content it passes on. Scores = q·k (scaled), softmax turns them into weights, and the output is the weighted sum of values, like a soft, differentiable dictionary lookup.

**13. How does self-attention compute a token's new representation?**
Attention where Q, K and V all come from the same sequence, so every token attends to the others (or earlier ones, with a causal mask). Output = softmax(QKᵀ/√dₖ + mask)V. It builds contextual representations: "bank" gets different vectors near "river" vs "loan". Cost is O(n²) in sequence length.

**14. Where is cross-attention used, and how does it differ from self-attention?**
Attention where queries come from one sequence and keys/values from another, e.g. the decoder attending to encoder outputs in translation, or text tokens attending to image features in some vision-language models.

**15. What goes wrong if you drop the 1/√dₖ factor in attention?**
If q and k components have unit variance, q·k has variance dₖ. Large scores push softmax into saturation (near one-hot), where gradients vanish. Dividing by √dₖ restores unit variance and keeps training stable.

**16. How does a causal mask enforce left-to-right prediction during training?**
Setting attention scores for future positions to −∞ before softmax (an upper-triangular mask), so token *t* only sees tokens ≤ *t*. It makes next-token training valid in parallel and matches how generation works.

**17. What do we gain by splitting attention into many heads?**
Split the model dimension into *h* heads, run attention independently in each lower-dimensional subspace, concatenate, and project. Heads can specialize (syntax, coreference, position, copying/induction) at roughly the same cost as one big head. (→ 2.2)

**18. What does the MLP block inside each Transformer layer do?**
The per-token MLP in each block: expand d → ~4d (or 8/3·d with gating), apply a nonlinearity, project back. It holds about two-thirds of a dense model's parameters and is thought to store much of the factual knowledge (key–value memories). MoE models replace it with routed experts.

**19. What is a gated MLP such as SwiGLU, and why did it become standard?**
A gated MLP: SwiGLU(x) = (SiLU(xW₁) ⊙ xW₃)W₂. The gate lets the network modulate information per dimension. Empirically it gives better quality than ReLU/GELU MLPs at the same compute, so Llama, Mistral, Qwen and others adopted it.

**20. How would you define generative AI, and which model families fall under it?**
Models that create new content (text, images, audio, video, code) by learning the data distribution, rather than only classifying or predicting labels. Main families: autoregressive transformers (LLMs), diffusion models (images, video), and older GANs/VAEs.

**21. What limits how much an LLM can read at once, and why should engineers care?**
The maximum number of tokens (prompt + output) the model can attend to at once, e.g. 128k–1M+. It caps how much instruction, history, documents and tool output fit, drives cost and latency, and determines whether you need RAG, summarization or compaction.

**22. Why can't we just give models unlimited context?**
Attention compute grows O(n²) and the KV cache grows linearly with length, so memory and latency rise fast. Models also only generalize reliably to lengths seen in training (position encodings extrapolate poorly), and long-range quality degrades ("lost in the middle", context rot).

**23. How does the temperature setting change a model's outputs?**
Logits are divided by T before softmax. T < 1 sharpens the distribution (more deterministic); T > 1 flattens it (more diverse, more errors); T → 0 is greedy. Use low T for extraction, classification and code; moderate T for creative writing.

**24. Why does the first token take longer to appear than the ones after it?**
The first token requires **prefill**: processing the entire prompt to build the KV cache, which is compute-heavy and scales with prompt length. Queueing and scheduling delays also land on it. After that, each decode step only processes one new token. That's why TTFT is reported separately from per-token latency.

**25. Contrast top-k and nucleus (top-p) sampling.**
Top-k keeps the k most likely tokens and renormalizes. Top-p keeps the smallest set whose cumulative probability ≥ p. Top-k uses a fixed count regardless of the distribution's shape (too many options when confident, too few when uncertain); top-p adapts to the shape. (→ 7.1, 16.6)

**26. Compare the common decoding strategies and give a failure mode for each.**
*Greedy*: deterministic, fails with repetition loops and bland text. *Beam*: finds high-likelihood sequences, good for translation, but gives generic, repetitive output in open-ended chat. *Top-k*: fails when k mismatches the distribution's spread. *Top-p*: robust default, but with high temperature the tail can still produce nonsense. *Temperature*: too high gives incoherence, too low gives repetition. Min-p and repetition penalties patch some failures.

**27. What are logits, and which generation controls operate on them?**
The raw, unnormalized scores the LM head outputs for each vocabulary token. Softmax turns them into probabilities. Generation manipulates logits before sampling: temperature scaling, top-k/top-p masking, repetition penalties, logit bias, and grammar masks for structured output.

**28. How does a model decide it has finished its answer?**
Special vocabulary tokens (e.g. `<|eot_id|>`, `</s>`) that mark the end of a turn. During post-training the model learns to emit them when its answer is complete. Generation also stops on max-token limits or client-specified stop sequences.

**29. A stop token and a stop sequence both end generation. How are they different?**
A stop token is a single vocabulary ID the model itself generates; the engine stops when it is sampled. A stop sequence is an arbitrary string (e.g. `"\nUser:"`) that the serving layer watches for in the decoded text; it may span several tokens, and the matched text is usually trimmed from the output.

**30. Why are residual connections essential in deep Transformers?**
Each sublayer's output is added to its input: x + f(x). This gives gradients a direct path through deep stacks, lets layers learn small refinements, and creates the "residual stream" that all layers read from and write to.

**31. When would you pick an open-weights model over a closed API, and vice versa?**
*Open weights* (Llama, Qwen, Mistral, DeepSeek): data control, on-prem/air-gapped deployment, fine-tuning freedom, predictable cost at high volume, no vendor lock-in; but you own serving, scaling and safety. *Closed APIs*: usually frontier quality, zero infrastructure, fast iteration; but per-token costs, data-sharing and residency concerns, rate limits and version churn. Many teams use APIs to prototype and open models for high-volume or sensitive workloads.

**32. Compare encoder-only, decoder-only and encoder–decoder models and their typical uses.**
Encoder-only (BERT): bidirectional attention, masked-LM training, best for classification, NER and embeddings. Decoder-only (GPT, Llama, Claude): causal attention, next-token training, best for generation and general-purpose assistants. Encoder–decoder (T5, BART): encoder reads input bidirectionally, decoder generates with cross-attention; strong for translation and summarization. (→ 2.5)

**33. Explain the KV cache and why decoding would be slow without it.**
During decoding, keys and values for past tokens don't change, so they are stored rather than recomputed. Each new token computes only its own Q, K, V and attends to the cache, cutting per-step work from re-processing the full sequence to O(n). Trade-off: the cache consumes a lot of GPU memory. (→ 7.3)

**34. Size the KV cache for a 70B-class model and explain how it caps batch size and context.**
Bytes = 2 × layers × KV heads × head_dim × seq_len × batch × bytes/element. Llama-3-70B (80 layers, 8 KV heads via GQA, dim 128, FP16): 2·80·8·128·2 ≈ 0.33 MB/token. 32 users × 8k tokens = 256k tokens ≈ 84 GB, more than many GPUs have after weights. Since memory left after weights is fixed, batch × context is capped: double the context, halve the batch. That's why GQA, KV quantization and paging matter.

**35. What techniques shrink the KV cache, and what do they trade away?**
Techniques that shrink the cache: architectural (MQA/GQA share KV heads; DeepSeek's MLA caches a compressed latent), quantization (FP8/INT4 KV), eviction (keep only important tokens, e.g. H2O; StreamingLLM keeps attention sinks + a recent window), sliding-window layers, and cross-layer sharing. Each trades some quality on long-range recall for memory.

**36. How is distillation used to make LLMs cheaper?**
Training a smaller student to imitate a larger teacher, via soft logits (KL to temperature-scaled teacher distribution) or, more commonly with LLMs, SFT on teacher-generated outputs (including reasoning traces). It yields cheaper, faster models that keep much of the teacher's quality on target tasks. (→ 5.6)

**37. How does a Mixture-of-Experts layer route tokens? Use Mixtral as the example.**
The dense MLP is replaced by several expert MLPs plus a router. Each token is sent to its top-k experts (Mixtral: 8 experts, top-2), and their outputs are combined using router weights. Mixtral 8×7B has ~47B total parameters but ~13B active per token, so it has the knowledge capacity of a large model at the compute cost of a smaller one. (→ 2.6)

**38. Dense vs sparse models: what changes for compute, memory and serving?**
Dense models use all parameters for every token. Sparse (MoE) models activate only a subset per token. Sparse models get more capacity per FLOP but need memory for all parameters, have load-balancing and communication challenges, and are harder to fine-tune and serve.

**39. Summarize the main architectural ideas in DeepSeek-V4.**
Per the Outcome School summary: it is a family of open MoE models (V4-Flash ~284B total / 13B active; V4-Pro ~1.6T total / 49B active) with 1M-token context. Key ideas: a hybrid compressed attention that alternates layers which compress every 4 tokens and select top-k entries with a lightweight indexer, and layers that compress every 128 tokens with dense attention, cutting KV cache and per-token compute at long context; widened, stabilized residual streams (mHC); the Muon optimizer for most weights; FP4 quantization-aware training for experts; and post-training that merges SFT/GRPO domain specialists through on-policy distillation. Check the technical report for exact figures.

**40. How does FlashAttention speed up attention without approximating it?**
An exact attention algorithm that is IO-aware: it tiles Q, K, V into fast on-chip SRAM and uses an online softmax (running max and sum) so the n×n score matrix is never written to slow HBM. Memory drops from O(n²) to O(n) and wall-clock time falls 2–4×, because attention is memory-bandwidth bound. (→ 2.7)

**41. Why is cross-entropy the training loss for language models?**
−Σ yᵢ log pᵢ: the negative log-probability the model assigns to the correct class or token. For LMs it's the average negative log-likelihood of each next token. Minimizing it equals minimizing KL divergence from the data distribution to the model.

**42. What does KL divergence measure, and where does it appear in LLM training?**
D_KL(P‖Q) = Σ P log(P/Q): the expected extra information (nats/bits) needed when using Q to encode samples from P. Always ≥ 0, zero only if P = Q, and not symmetric. Used in distillation, as the RLHF penalty keeping the policy near the reference model, and in VAEs.

**43. What does a perplexity number tell you, and when is it misleading?**
exp(average negative log-likelihood per token). It is the model's effective branching factor: perplexity 10 means as uncertain as picking uniformly among 10 tokens. Lower is better; it is only comparable across models with the same tokenizer and test data, and correlates loosely with downstream usefulness.

**44. How does grouped-query attention cut memory compared with standard multi-head attention?**
In MHA each query head has its own K and V heads. In GQA, groups of query heads share one K/V head (e.g. 64 query heads, 8 KV heads). The KV cache shrinks by the group factor (8× here) with little quality loss; MQA is the extreme with a single KV head. (→ 2.2)

**45. How does sliding-window attention still let long-range information flow?**
Each token attends only to the previous *w* tokens instead of the whole history, making cost O(n·w) and the KV cache bounded (a rolling buffer). Information still flows further because stacking L layers gives a receptive field of about L·w. Used in Mistral 7B and in alternating layers of models like Gemma.

**46. What are attention sinks, and why do streaming models keep them?**
Models dump a lot of attention onto the first few tokens (often BOS), which act as a "no-op" place for softmax mass to go when nothing is relevant. If a sliding-window cache evicts those tokens, quality collapses. StreamingLLM keeps the first few sink tokens plus a recent window, allowing stable generation over effectively unbounded streams.

**47. Explain rotary position embeddings and why they beat learned absolute positions.**
RoPE rotates each pair of Q and K dimensions by an angle proportional to position (frequencies θᵢ = base^(−2i/d)). The dot product of a rotated q at position m and k at position n depends only on (m − n), giving relative position for free. It adds no parameters, works with linear-attention variants, and can be extended to longer contexts with interpolation (PI, NTK scaling, YaRN); learned absolute embeddings can't represent unseen positions. (→ 2.4, 16.5)

**48. What does LayerNorm compute, and why not BatchNorm?**
For each token vector, subtract the mean and divide by the standard deviation across features, then apply learned scale γ and shift β. Unlike BatchNorm it doesn't depend on batch statistics, so it works for variable-length sequences and batch size 1.

**49. How does RMSNorm simplify LayerNorm?**
x / √(mean(x²) + ε) · γ, so LayerNorm without mean subtraction or bias. Cheaper and empirically as good, so most modern LLMs (Llama, Mistral) use it.

**50. Why did Transformers move from Post-Norm to Pre-Norm?**
Post-Norm normalizes after the residual add, so gradients pass through every normalization and deep models become unstable without careful warmup. Pre-Norm normalizes the sublayer input and leaves the residual path untouched, giving a clean gradient highway and stable training at depth. A final norm is added before the LM head.

**51. What did the Chinchilla scaling results change about model size versus training data?**
Loss falls as a power law in parameters N, data D and compute C (≈ 6ND FLOPs). Chinchilla found compute-optimal training uses roughly 20 tokens per parameter, so many earlier models were under-trained. In practice teams over-train smaller models far beyond 20 tokens/param because inference cost scales with model size. (→ 4.3)

**52. Scenario: the model keeps breaking your required output format. What do you do?**
Use the provider's structured-output / JSON-schema mode or constrained decoding (grammar masks) to guarantee validity. Put the schema and one or two examples in the prompt, keep instructions near the end, lower temperature, and prefill the opening brace where supported. Validate with Pydantic and retry with the error message. If it still fails at scale, fine-tune on correctly formatted examples.

**53. Scenario: documents are too long for the context window. What are your options?**
Retrieve only relevant chunks (RAG) instead of sending everything; map-reduce or refine summarization over chunks; hierarchical summaries; compress with an extraction pass; use a longer-context model if cost allows; or use agentic search (let the model navigate sections). Measure answer quality against a full-context baseline on a sample.

**54. Scenario: the model invents answers instead of admitting uncertainty. How do you fix that?**
Explicitly allow and reward abstention in the prompt ("If the answer isn't in the documents, say you don't know"); ground with RAG and require citations; add a retrieval-score or answerability check before generation; use self-consistency (disagreement across samples signals uncertainty); and include unanswerable examples in evals and fine-tuning data.

**55. Scenario: answers are far longer than users want. How do you rein them in?**
Specify length concretely ("≤ 3 sentences", "under 100 words") and show a short example; set max_tokens as a hard cap; ask for a specific structure; tell it to skip preambles and recaps; and for persistent issues, fine-tune or DPO on concise responses. Note that RLHF reward models often reward length, which is part of the cause.

**56. Scenario: a model regurgitates confidential text it was trained on. How do you stop it?**
Remove or dedupe sensitive data before training (duplicates drive memorization); scrub PII and secrets; train with differential privacy if necessary; add output filters that detect verbatim leakage (n-gram matching against the sensitive corpus, PII/secret scanners); and test with extraction attacks. If already leaked in deployed weights, retrain or fine-tune with unlearning methods and roll back the model.

**57. Scenario: a coding assistant keeps suggesting deprecated APIs. What's the fix?**
Ground it with current documentation via RAG (version-specific docs, changelogs); pass the project's dependency versions in context; add linters, type checkers and tests that run on generated code and feed errors back; give tools to look up docs; and fine-tune on recent code if you control the model.

**58. Scenario: critical domain terms get chopped into odd subword pieces. What can you do?**
Measure the impact first: often the model handles split terms fine. If not: add domain tokens to the vocabulary and resize embeddings (initialize new embeddings as the mean of their subword pieces), then continue pretraining on domain text so they're learned; or train a domain tokenizer for a from-scratch model. For retrieval, use hybrid search so exact terms still match.

**59. Scenario: long generations exhaust GPU memory through the KV cache. How do you cope?**
GQA/MQA models; KV quantization (FP8/INT4); PagedAttention to avoid fragmentation; sliding windows with attention sinks; eviction policies (H2O, SnapKV); offloading cold KV to CPU memory; prefix sharing across requests; and limiting max context or batch size per replica.

**60. Scenario: training on long documents runs out of memory. How do you scale attention?**
FlashAttention first (memory becomes linear). Then gradient checkpointing for training, sliding-window or sparse attention, context parallelism / ring attention across GPUs, RoPE scaling plus long-context fine-tuning, or architectural hybrids (SSM layers such as Mamba). Or avoid the long context entirely with retrieval or chunked processing.

**61. Scenario: the distilled small model can't match the teacher on multi-step reasoning. What next?**
Distill reasoning traces (chain of thought), not just final answers; increase coverage of hard examples and filter teacher outputs for correctness; use on-policy distillation (student generates, teacher scores or corrects); add RL with verifiable rewards on the student; or pick a larger student. Some capability gaps are capacity-bound.

**62. Scenario: alignment training made the model safer but weaker on hard tasks. How do you recover capability?**
Mix capability data (math, code, reasoning) into preference and RL training; tune the KL coefficient so the policy doesn't drift too far; make safety data precise (refuse what's actually harmful, help with borderline-but-fine requests) to reduce over-refusal; use separate safety classifiers rather than baking everything into the model; and track capability benchmarks alongside safety metrics at every checkpoint.

**63. Scenario: the policy learned to score high on the reward model without getting better. What do you do?**
Find the exploit by reading high-reward samples (often length, flattery, formatting). Then: strengthen the KL penalty, use reward-model ensembles or uncertainty penalties, normalize for length, retrain the RM on adversarial examples the policy found, add rule-based or verifiable rewards where possible, and stop training earlier (reward overoptimization grows with steps).

**64. Scenario: the chatbot forgets earlier details after a dozen turns. How do you fix memory?**
Check whether history is actually being sent and how it's truncated. Then use a token budget with a sliding window of recent turns plus a rolling summary of older ones; extract durable facts into structured memory; retrieve relevant past turns by similarity; and place key instructions in the system prompt so they're never truncated.

**65. Scenario: answers go wrong when a user changes subject mid-chat. How do you handle it?**
Detect topic shifts (a classifier or embedding-similarity drop between turns), rewrite the query to be standalone, re-run retrieval for the new topic instead of reusing stale context, and segment memory by topic so irrelevant history doesn't pollute the prompt. Evaluate with multi-topic conversation test cases.

**66. Scenario: the QA bot answers even when the documents don't contain the answer. How do you detect that?**
Add an explicit "not answerable" option in the prompt with examples; gate on retrieval relevance scores or a cross-encoder threshold; run an answerability classifier or LLM judge ("is the answer supported?"); check groundedness of the generated answer with NLI; and include unanswerable questions in eval and training data. Track abstention precision and recall.

**67. Scenario: summaries include facts that aren't in the source. How do you prevent it?**
Lower temperature; instruct to use only source information; summarize chunk by chunk to avoid lost-in-the-middle; add a faithfulness check (extract claims, verify each against the source with NLI or a judge) and regenerate or drop unsupported claims; ask for supporting quotes; and evaluate with faithfulness metrics on a labeled set.

**68. Scenario: long outputs start looping and repeating phrases. What do you change?**
Use sampling instead of greedy; apply repetition, frequency or presence penalties or no-repeat n-gram constraints; tune temperature and top-p; generate long outputs in planned sections; and check for degenerate prompts or fine-tuning data with repeated text.

**69. Can a Transformer process images? Explain how.**
Yes. Vision Transformers split an image into patches (e.g. 16×16 pixels), linearly embed each patch as a token, add position embeddings, and run a standard transformer. Vision-language models connect an image encoder to an LLM through a projector so image patches become tokens the LLM attends to. (→ 14.2)

**70. What are small language models good for, and how are they built?**
Models of roughly 0.5–10B parameters (Phi, Gemma, Llama 3.2 1B/3B, Qwen small, SmolLM) built for low latency, low cost, on-device and edge use. They rely on high-quality and synthetic data, heavy over-training and distillation from larger models. Great for narrow fine-tuned tasks, routing and classification; weaker on broad knowledge and complex reasoning.

**71. What makes a reasoning model different from a standard chat model?**
Models (OpenAI o-series, DeepSeek-R1, Claude extended thinking, Gemini thinking) that generate a long internal chain of thought before answering, trading test-time compute for accuracy on math, code, science and planning. Trained mainly with RL on verifiable rewards. Costlier and slower; can overthink easy problems. (→ 14.1)

**72. What is a System One decision model such as Jev?**
Per the Outcome School write-up: a "System One Model" returns a *decision* instead of text. Jev, announced by TypeSafe AI in September 2026, takes a state (text, list of texts or JSON) and a set of questions with fixed allowed answers, and returns typed answers (a choice, a score in a range, or yes/no) with calibrated probabilities, all in one parallel pass (reported ~70–500 ms). It is trained for calibration (rewarding probabilities that match outcomes) and cannot generate free text or explain itself. Think of it as a fast, calibrated classifier/decision layer next to LLMs. Verify details from the vendor before relying on them.

**73. What does it mean for a model to be autoregressive?**
Models that factor the joint probability as a product of conditionals, p(x) = Π p(xₜ | x₍<ₜ₎), and generate one element at a time conditioned on everything generated so far. GPT-style LLMs are autoregressive; generation is sequential, which is why decoding latency matters.

**74. Causal language modeling vs masked language modeling: what's the difference?**
Autoregressive (causal) LM predicts the next token from left context only; natural for generation. Masked LM (BERT) hides ~15% of tokens and predicts them from both sides; gives strong bidirectional representations for understanding tasks but isn't a natural generator. Only masked positions give a training signal, versus every token in causal LM.

**75. Explain PPO and its role in RLHF.**
A policy-gradient RL algorithm that limits how far each update moves the policy by clipping the probability ratio π_new/π_old to [1−ε, 1+ε], using advantages from a learned value function (GAE). In RLHF it maximizes reward-model score minus a KL penalty to the reference model. Needs policy, reference, reward and value models in memory. (→ 5.2)

**76. Explain DPO and why it needs no reward model.**
Optimizes preferences directly without a reward model or RL sampling. Using the closed-form solution of the KL-constrained RLHF objective, it trains with a logistic loss that raises the policy/reference log-ratio for chosen responses relative to rejected ones. Simple and stable, but offline. (→ 5.3, 16.10)

**77. Explain GRPO and what it removes from PPO.**
PPO variant from DeepSeekMath that drops the value model. For each prompt it samples a group of responses, scores them (often with a verifier), and uses each response's reward normalized by the group mean and std as its advantage. Less memory, works well with sparse verifiable rewards; core of DeepSeek-R1's reasoning training. (→ 5.4)

**78. What is a recursive language model, and what problem does it solve?**
An inference pattern where the full input lives in an external environment (e.g. a Python variable) rather than the prompt. The model writes code to inspect and split it and calls itself or other models on the pieces, possibly recursively, then combines the short results. It handles inputs far beyond the context window and avoids context rot, at the cost of many calls, latency and harder debugging.

**79. How can an LLM keep learning new things without forgetting old ones?**
Updating a model with new knowledge or skills over time without catastrophic forgetting. Approaches: replay of old data, regularization (EWC, KL to the previous model), parameter isolation (new adapters per task), model merging, and, most commonly in practice, keeping knowledge outside the weights (RAG, memory, tools) so the model needn't be retrained.

**80. What is recursive self-improvement, and why do safety researchers watch it?**
A system improving its own ability to improve: e.g. an AI that does AI research, producing better successors that do even better research. It could produce rapid capability growth, which is why it's central to AI safety discussions. Today's partial forms include models generating training data, writing training code, and agents that optimize their own prompts or scaffolds.

**81. How do diffusion language models generate text without going left to right?**
Instead of left-to-right generation, they start from a sequence of fully masked (noised) tokens and iteratively denoise: a bidirectional transformer predicts many tokens in parallel at each step, the most confident are kept, and the rest are re-masked and refined (e.g. LLaDA, Mercury, Gemini Diffusion). Benefits: parallel decoding (fast), global editing, infilling. Challenges: fixed or variable output length, no standard KV cache, and quality gaps on reasoning versus autoregressive models.

**82. How can you watermark LLM-generated text and detect it later?**
A common scheme (Kirchenbauer et al.): at each step, hash the previous token to seed a pseudo-random split of the vocabulary into "green" and "red" lists, and add a small bias δ to green logits. Text then contains statistically too many green tokens; a detector with the key computes a z-score. Google's SynthID-Text uses tournament sampling for the same effect. Weaknesses: paraphrasing, translation, short texts and low-entropy outputs weaken detection.

**83. Compare RNNs and Transformers on training, inference and long-range memory.**
RNNs process tokens sequentially with a hidden state: O(n) inference with constant memory, but no parallel training across time and difficulty with long-range dependencies (vanishing gradients). Transformers attend to all positions in parallel: excellent long-range modeling and parallel training, but O(n²) attention and a KV cache that grows with length. Modern SSMs (Mamba) and linear-attention models try to combine RNN-like inference with transformer-like training.

## 20.2 Prompting and Context


**1. Why does prompt design matter so much in LLM products?**
Designing the instructions, context, examples and output format given to a model to get reliable results. It's the cheapest, fastest lever on quality: changing a prompt takes minutes, while fine-tuning takes days. In production it's treated like code: versioned, tested against evals and reviewed. (→ Part 8)

**2. Show the difference between zero-shot, one-shot and few-shot prompts with a quick example.**
*Zero-shot*: instruction only ("Classify this review as positive or negative: …"). *One-shot*: one worked example before the input. *Few-shot*: several diverse examples (e.g. 3–5 labeled reviews), which fixes format and edge-case behavior. Examples are powerful signals, so the model will copy their length, style and quirks.

**3. How is in-context learning different from fine-tuning?**
In-context learning is the model adapting to a task from instructions and examples in the prompt, with no weight updates; it lasts only for that call. Fine-tuning changes the weights with gradient descent, so the behavior persists and no prompt tokens are spent, but it needs data, compute and redeployment.

**4. When does asking for step-by-step reasoning help, and when is it wasted?**
Asking the model to reason step by step before giving the answer, either with "think step by step" or with few-shot examples that include reasoning. Use it for multi-step math, logic, planning and complex analysis. It adds tokens and latency and helps little on simple lookups. Reasoning models do it natively, so give them goals rather than prescribed steps.

**5. How does self-consistency use multiple samples to improve accuracy?**
Sample several chain-of-thought answers at non-zero temperature and take the majority final answer. Different reasoning paths make different errors, so voting cancels some of them. It costs N× tokens; agreement rate doubles as a confidence signal.

**6. What is tree-of-thought prompting, and when is it worth the cost?**
Treat reasoning as a search over partial solutions: the model proposes several next "thoughts", evaluates them (self-scoring or a verifier), and explores promising branches with BFS/DFS or beam search, backtracking from dead ends. Helps on puzzles and planning; expensive.

**7. Describe the ReAct pattern of interleaving reasoning and actions.**
The model alternates Thought (reasoning about what to do), Action (a tool call such as search), and Observation (the tool result fed back), repeating until it can answer. It grounds reasoning in real information and is the basis of most tool-using agents.

**8. What does a system prompt control, and what can't it guarantee?**
A privileged instruction block, set by the developer, that defines role, rules, tone, tools and output format for the whole conversation. Models are trained to weight it above user messages (instruction hierarchy), but it isn't a security boundary: assume users can extract or work around it.

**9. How do you get reliably structured JSON or XML out of a model?**
Prefer native structured-output or JSON-schema modes or constrained decoding. Otherwise: give the exact schema, an example output, clear field descriptions and rules for missing values; use XML tags to separate input sections; prefill the opening brace; set low temperature; then validate and retry with the error.

**10. What is prompt injection, and which defenses actually help?**
Inputs that try to override the system's instructions: directly from the user ("ignore previous instructions") or indirectly through retrieved documents, web pages, emails or tool outputs. Defenses: treat external content as data and delimit it clearly, least-privilege tools, human confirmation for side effects, input/output classifiers, instruction-hierarchy-trained models, and architectures that isolate untrusted content. No defense is complete, so limit blast radius. (→ 12.1)

**11. What are the common jailbreak techniques, and how are models hardened against them?**
Getting a model to produce content it was trained to refuse. Techniques: role-play and persona ("you are DAN"), hypothetical or fictional framing, obfuscation (encodings, other languages, typos), many-shot jailbreaking with long fake dialogues, gradient-optimized adversarial suffixes, and multi-turn escalation. Defenses: safety training, input/output classifiers, monitoring, red-teaming.

**12. How would you cut a prompt's cost and latency without hurting quality?**
Shorten instructions and remove redundant examples; put stable content first to use prompt caching; retrieve fewer, better chunks; cap output length and request concise formats; use smaller models for simple steps and route only hard ones up; batch offline work; and cache responses for repeated queries. Measure quality on evals after each cut.

**13. Prompt engineering vs prompt tuning: what's the difference?**
Prompt engineering writes discrete natural-language prompts by hand (or with automated search). Prompt tuning learns continuous "soft prompt" embedding vectors by gradient descent while keeping the model frozen; they aren't human-readable and need model access. (→ 6.4)

**14. What makes a prompt template production-ready?**
A parameterized prompt with placeholders filled at runtime (user input, retrieved docs, date, user profile). Good templates: clear sections with delimiters, escaped or clearly wrapped user content, explicit output format, versioned in source control, unit-tested for rendering and evaluated on a test set before each change.

**15. How should a stateless model handle a long multi-turn conversation?**
The model is stateless, so resend relevant history each call within a token budget: recent turns verbatim, older turns summarized, durable facts in a memory store, key rules in the system prompt. Rewrite follow-up questions to be standalone before retrieval. Persist conversation state server-side by session ID.

**16. Does giving the model a persona help? When?**
Assigning a persona ("You are a senior tax accountant"). It sets vocabulary, tone and level of detail and can focus the model on domain conventions. It doesn't add knowledge the model lacks; specific instructions and context matter more than the title.

**17. How do you break a complex task into a chain of prompts?**
Splitting a task into sequential LLM calls where each output feeds the next (e.g. extract facts → analyze → draft → critique → format). Design: one clear job per step, structured outputs between steps, validation gates between them, and separate evals per step so you can find where quality breaks.

**18. What's your process for measuring and improving a prompt?**
Build an eval set of real and edge-case inputs with expected outputs or rubrics; score with deterministic checks plus a validated LLM judge; do error analysis on failures; change one thing at a time; compare versions on the same set with confidence intervals; and keep regression cases so fixes don't break old behavior. (→ 11.4)

**19. How can a model be used to write or improve prompts?**
Prompts that instruct a model to write or improve other prompts: e.g. "Here is a task description and failing examples; write a better system prompt." Used for prompt bootstrapping and automated prompt optimization (APE, OPRO, DSPy optimizers), which need a metric and dataset to judge candidates.

**20. What are typical ways prompts fail, and how do you debug them?**
Ambiguous instructions, conflicting rules, examples the model over-copies, important instructions buried in the middle, missing context, format drift, and the model guessing instead of saying it doesn't know. Debug by reading many outputs, isolating failing cases, asking the model to explain its interpretation, simplifying the prompt, and testing each change on the eval set.

**21. How do you make a prompt hold up against edge cases and hostile input?**
Enumerate edge cases (empty input, very long input, other languages, off-topic, malicious) and add them to the test set; give explicit instructions for each (refuse, ask for clarification, default value); wrap user input in delimiters; validate outputs; and add input classifiers for abuse and injection.

**22. Why do models miss information placed in the middle of long prompts?**
Models use information at the beginning and end of long contexts better than information in the middle (Liu et al., 2023), giving a U-shaped accuracy curve. Mitigate by putting key instructions at the start and the question at the end, ranking retrieved chunks so the best are at the edges, and sending less context.

**23. Why do production systems need output parsers?**
Code that turns raw model text into typed data (JSON → Pydantic objects, extracting code blocks, enums) and validates it. LLM output is probabilistic, so parsers catch malformed or missing fields and trigger retries or repair, keeping downstream systems safe.

**24. What changes when your prompts must work in many languages?**
Tell the model which language to respond in (often "respond in the user's language"); keep instructions in English if the model follows English best, but give in-language examples; watch tokenization cost for non-Latin scripts; use multilingual embedding models for retrieval; and evaluate per language with native speakers or translated test sets.

**25. Scenario: few-shot results vary a lot between near-identical inputs. How do you stabilize them?**
Lower temperature; use more diverse, representative and consistently formatted examples; dynamically select examples most similar to each input (retrieval-based few-shot); add explicit decision rules for borderline cases; constrain the output format; and use self-consistency voting for critical decisions.

**26. Scenario: small wording changes flip your LLM classifier's labels. What do you do?**
Measure it by testing paraphrased prompts. Then: define labels precisely with examples, use structured output with enum labels, ensemble over several prompt variants, calibrate thresholds on a labeled set, use a stronger model, or fine-tune a small classifier, which is far more stable than prompting for high-volume classification.

**27. Scenario: users are extracting business rules from your system prompt. How do you protect them?**
Assume system prompts are extractable. Move sensitive logic out of the prompt into code and tools (the model calls a pricing function instead of reading pricing rules), keep secrets out entirely, add output filters that detect large overlaps with the system prompt, monitor for extraction attempts, and add instructions not to reveal it as a soft layer only.

**28. Scenario: an injection attack makes your agent print its system prompt. How do you defend it?**
Same principle: nothing secret in the prompt. Then: delimit untrusted content and label it as data, use models trained on instruction hierarchy, filter tool outputs for instruction-like text, detect and block outputs that reproduce the system prompt, restrict which tools can send data externally, and red-team with injection test suites.

**29. Scenario: chain-of-thought isn't improving accuracy. What do you check?**
Check whether the model is too small (CoT gains are weak in small models) or is a reasoning model already (explicit CoT can hurt). Make sure the answer is extracted only after the reasoning; give worked examples that show the right decomposition; add self-consistency voting; check that the task actually needs reasoning versus missing knowledge (then add context); and verify errors aren't from the answer parser.

**30. Scenario: quality is fine in English but poor in other languages. How do you fix it?**
Measure per-language quality first. Choose a model with strong multilingual training; use multilingual embeddings and per-language indexes or translations for retrieval; add in-language few-shot examples; consider translate → process → translate-back for low-resource languages; localize safety filters; and build per-language eval sets.

**31. Scenario: zero-shot transfer from English to other languages underperforms. What would you try?**
Add even a small amount of target-language labeled or synthetic (machine-translated) data; few-shot in the target language; translate-train or translate-test; continue pretraining on target-language text if you own the model; and check that tokenization isn't badly fragmenting the target script.

## 20.3 Adapting Models: Fine-Tuning and Alignment


**1. When is fine-tuning the right tool?**
Continuing training of a pretrained model on task- or domain-specific data to change its behavior. Fine-tune when prompting and RAG can't reach the bar on *behavior*: strict formats, consistent tone or style, a narrow task at lower latency/cost (distilling into a small model), specialized reasoning patterns, or domain language. Don't fine-tune to inject frequently changing facts; use RAG. (→ 6.1)

**2. Full fine-tuning vs parameter-efficient methods: what are the trade-offs?**
Full fine-tuning updates all weights: highest ceiling but needs ~16 bytes/param of memory with Adam, a full model copy per task, and risks more forgetting. PEFT (LoRA, adapters, prompt tuning) trains a small set of extra parameters with the base frozen: far less memory, small swappable artifacts, many tasks per base model, usually close to full-FT quality.

**3. Explain how LoRA works.**
Low-Rank Adaptation freezes W₀ and learns ΔW = (α/r)·BA, where B (d×r) and A (r×k) have small rank r. B starts at zero so training begins at the base model. Trainable parameters drop by 100–1000×, and BA can be merged into W₀ after training, so there's no inference overhead. (→ 6.2, 16.9)

**4. How does QLoRA make big-model fine-tuning fit on one GPU?**
LoRA on top of a base model quantized to 4-bit NormalFloat (NF4), with double quantization of the scale constants and paged optimizers to absorb memory spikes. Gradients flow through the dequantized 4-bit weights into BF16 LoRA adapters. A 7B model fits in ~6–10 GB and a 65–70B model on a single 48–80 GB GPU. (→ 6.3)

**5. Walk through the mechanics of a fine-tuning run.**
Prepare (input, target) examples in the model's chat format; tokenize; run forward passes; compute cross-entropy on target tokens only (prompt tokens masked); backpropagate; update weights (or adapter weights) with AdamW at a small learning rate with warmup and decay; evaluate on held-out data and task metrics; repeat for 1–3 epochs; save and deploy or merge adapters.

**6. How do prefix tuning and prompt tuning differ from LoRA?**
*Prompt tuning* learns a few soft-token embeddings prepended at the input layer only. *Prefix tuning* learns key/value vectors prepended at every layer's attention. Both leave weights untouched and steer through attention; they're very parameter-efficient but usually weaker and less stable than LoRA, which directly modifies weight matrices. They also consume part of the context length.

**7. What are adapter layers?**
Insert small bottleneck MLP modules (down-project → nonlinearity → up-project, with a residual) inside each transformer layer and train only them. Parameter-efficient and modular, but unlike LoRA they add inference latency because they can't be merged into the weights.

**8. Contrast pretraining, supervised fine-tuning and preference optimization.**
*Pre-training*: next-token prediction on trillions of tokens of raw text; learns language, knowledge and reasoning. *SFT*: training on curated (prompt, ideal response) pairs; learns instruction-following, format and the assistant role. *Preference optimization*: learns from comparisons of better vs worse responses (via reward model + RL, or directly with DPO), improving helpfulness, harmlessness and nuance beyond imitation. (→ 5.1)

**9. How does RLHF align a model?**
Humans compare model responses; a reward model learns to predict their preferences; the policy is then optimized with RL (usually PPO) to maximize the reward minus a KL penalty that keeps it close to the SFT model. It made models like InstructGPT and ChatGPT far more helpful and safer than SFT alone. (→ 5.2)

**10. How is a reward model built and trained?**
An LM (often initialized from the SFT model) with a scalar output head, scoring how good a response is for a prompt. Trained on human preference pairs with the Bradley–Terry loss −log σ(r(chosen) − r(rejected)). Key issues: annotator noise, length and style biases, and policies exploiting its blind spots.

**11. What did Deep RL from Human Preferences (2017) show?**
Christiano et al. (2017, OpenAI and DeepMind). Instead of hand-writing reward functions, humans compared short video clips of agent behavior in Atari and MuJoCo; a reward model was learned from those comparisons and used to train the RL agent. With about an hour of human feedback it learned behaviors like a simulated backflip. The same recipe was later applied to summarization and then to InstructGPT.

**12. Why did many teams switch from PPO-based RLHF to DPO, and when is online RL still preferable?**
DPO needs no reward model, no sampling during training and no value network; it is a stable supervised-style loss with two models instead of four, and far easier to tune. Online RL is still better when exploration matters: the model learns from its own current outputs, can exceed the preference data, and works with verifiable rewards (math, code, tool use). Frontier reasoning models rely on online RL (PPO/GRPO-style). Iterative/online DPO is a middle ground.

**13. What is instruction tuning, and why do chat models need it?**
SFT on diverse instruction–response pairs across many tasks (FLAN, Alpaca-style, curated or synthetic). It teaches a base model to follow instructions zero-shot, use the chat format, and behave as an assistant rather than continuing text.

**14. How do you build a fine-tuning dataset?**
Define the target behavior and success metrics; collect real examples (logs, expert-written), augmented with filtered synthetic data; clean (dedupe, fix errors, remove PII, balance classes and lengths); format into the exact chat template with roles; split train/validation/test with no leakage; and check quality by reading samples. A few thousand high-quality examples often beat a much larger noisy set.

**15. What is catastrophic forgetting, and how do you avoid it?**
Losing general capabilities when fine-tuning on a narrow distribution. Prevent with LoRA/PEFT, low learning rate and few epochs, mixing in general instruction data (replay), regularization toward the base model, model merging, and regression evals on general benchmarks after each run. (→ 6.5)

**16. Prompting, RAG or fine-tuning: how do you decide?**
Start with prompting (fast, cheap). Add RAG when the gap is knowledge: private, fresh or citable facts. Fine-tune when the gap is behavior, format, style, a narrow skill, or cost/latency (a small model replacing a big one) and you have good data. Combine them when needed. (→ 6.1)

**17. How do you judge whether a fine-tuned model is actually better?**
Task metrics on a held-out test set that mirrors production (accuracy, F1, exact match, pass rate, or rubric scores via a validated LLM judge); side-by-side comparison with the base model and the prompted baseline; general-capability regression benchmarks; safety and refusal checks; format-compliance rate; and latency/cost. Loss alone isn't enough.

**18. How do you use synthetic data for fine-tuning without hurting quality?**
Using LLMs to create training data: generating instructions (Self-Instruct, Evol-Instruct), answers from a stronger teacher, paraphrases, edge cases, or reasoning traces. Control quality with diverse seeds and personas, filtering (LLM judges, verifiers, dedup), human spot checks, and avoiding eval contamination. Check model licenses and provider terms before training on generated outputs.

**19. Which hyperparameters matter most when fine-tuning?**
Learning rate (full FT ~1e-5–5e-5; LoRA ~1e-4–2e-4) with warmup and cosine/linear decay; epochs (1–3; more risks overfitting); effective batch size (via gradient accumulation); max sequence length and packing; LoRA rank r (8–64), alpha (≈ r or 2r), dropout and target modules (all linear layers usually best); weight decay; and for DPO, β (~0.1).

**20. Work out the GPU memory for a 7B model under full fine-tuning (bf16, Adam), LoRA and QLoRA.**
*Full FT*: weights 2 B + grads 2 B + FP32 master 4 B + Adam m and v 8 B ≈ 16 B/param → 7B × 16 ≈ **112 GB** plus activations, so multiple 80 GB GPUs with ZeRO/FSDP or offload. *LoRA*: frozen BF16 weights 14 GB + adapters (~20–80M params with their grads and optimizer states, a few hundred MB to ~1 GB) + activations (reduced with gradient checkpointing) → roughly **18–30 GB**, fits a 24–40 GB GPU. *QLoRA*: 4-bit weights ≈ **3.5–4 GB** + adapters + activations → roughly **6–12 GB**, fits a consumer 12–16 GB card for modest sequence lengths.

**21. How would you adapt a model to a specialist domain such as law, medicine or finance?**
Decide whether you need knowledge (continued pretraining on domain text, plus RAG) or behavior (SFT on domain tasks). Build data with domain experts, including terminology, formats and edge cases; check tokenizer coverage; mix in general data to avoid forgetting; evaluate with domain benchmarks and expert review; and add safety constraints, since these are high-stakes domains (disclaimers, refusal of out-of-scope advice, citations).

**22. When does continued pretraining make sense?**
Continuing the next-token objective on a large unlabeled domain corpus (billions of tokens) before SFT. Use it when the domain has distinct vocabulary and knowledge poorly covered in pretraining (chemistry, legal, a non-English language, code in a niche language). Mix in general data and use a re-warmed but low learning rate to limit forgetting.

**23. How can several LoRA adapters be combined?**
Options: serve them separately and switch per request (multi-LoRA serving); linearly combine the deltas (weighted sum of each BA); or use merging methods that resolve conflicts, such as TIES (trim small deltas, resolve sign conflicts) and DARE (randomly drop and rescale deltas), or SVD-based merging. Always evaluate the merged model on every source task, since interference is common. (→ 6.6)

**24. SFT vs alignment training: what does each teach?**
SFT imitates demonstrations: it learns what to say from examples of good responses. Alignment training (RLHF, DPO, Constitutional AI, RL) optimizes against preferences or rewards, using signal about what's *better* and *worse*, so it can improve nuanced qualities such as helpfulness, honesty and harmlessness, and calibrated refusals that are hard to demonstrate directly.

**25. How does RLAIF differ from RLHF?**
RL from AI Feedback: an AI model, guided by principles or rubrics, produces the preference labels instead of humans. It is cheaper, faster and more scalable, and labels are consistent, but it inherits the labeling model's biases and blind spots. Often combined with human feedback for calibration.

**26. How does Constitutional AI differ from standard RLHF?**
Anthropic's method: (1) the model critiques and revises its own responses against a written set of principles (a constitution), and is fine-tuned on the revisions; (2) RL uses AI-generated preference labels judged against the constitution (RLAIF). Unlike classic RLHF, harmlessness feedback comes mostly from AI judgment guided by explicit, inspectable principles rather than large volumes of human harmlessness labels. (→ 5.5)

**27. What is RL with verifiable rewards, and when does it beat a learned reward model?**
RL with Verifiable Rewards: the reward comes from a programmatic check (unit tests pass, math answer matches, output parses, constraint satisfied). It beats learned reward models whenever correctness can be checked automatically, because it can't be flattered or gamed the way a reward model can, scales without human labels, and drives reasoning gains. It doesn't apply to subjective qualities like tone or helpfulness. (→ 5.4)

**28. What should you check legally before distilling from another model?**
Training a student on a teacher's outputs (or logits) to copy its capability more cheaply. Legal considerations: many commercial API terms prohibit using outputs to develop competing models; open-model licenses may restrict use, naming or user counts (e.g. Llama license terms), or require attribution; copyright and privacy of the prompts and source data; and disclosure obligations in regulated settings. Check licenses and get legal review before shipping a distilled model.

**29. Scenario: a fine-tuned model states wrong facts because of bad training data. How do you fix it?**
Audit the data: sample and review, find systematic errors (wrong labels, outdated facts, conflicting examples), use an LLM or expert pass to flag suspicious examples, and trace bad outputs back to similar training examples. Clean or relabel, dedupe, remove contradictions, retrain, and add a factuality eval. Move factual knowledge to RAG where possible.

**30. Scenario: you're building a domain assistant. How do you choose between LoRA and full fine-tuning?**
Default to LoRA: cheaper, faster iteration, less forgetting, easy rollback, and multi-adapter serving. Choose full fine-tuning when you have a lot of data (hundreds of millions of tokens or more), a large distribution shift (new language, heavy domain knowledge), LoRA plateaus below the bar in experiments, and you can afford the compute and serving of a separate model. Run a small comparison on your eval set before committing.

**31. Scenario: the fine-tuned model reproduces training examples word for word. What do you change?**
Fewer epochs and early stopping on validation loss; lower learning rate; deduplicate training data; more diverse data or augmentation (paraphrases); smaller LoRA rank, dropout or weight decay; and test for verbatim regurgitation with extraction probes.

**32. Scenario: after domain fine-tuning, the model lost general skills. How do you restore them?**
Mix general instruction data into training (5–30% replay); use LoRA instead of full FT or a lower rank; reduce learning rate and epochs; merge the fine-tuned and base weights (interpolate); and track general benchmarks during training to pick a checkpoint that balances both.

**33. Scenario: annotators disagree a lot on preference labels. How do you raise data quality?**
Diagnose: are guidelines ambiguous, tasks too subjective, or annotators poorly trained? Fix guidelines with clear rubrics and examples; train and calibrate annotators with gold questions; measure inter-annotator agreement (Cohen's/Fleiss' κ) per task type; collect multiple labels per item and aggregate; allow "tie" or "both bad"; drop or down-weight low-agreement items; and use expert annotators for specialized domains.

## 20.4 Serving Hardware and Scale


**1. How do you make LLM inference faster in production?**
Measure TTFT vs per-token latency first. Then: efficient engines (vLLM, SGLang, TensorRT-LLM) with continuous batching and paged KV; quantization (FP8, INT4 weight-only) for memory-bound decode; speculative decoding; prefix caching; FlashAttention kernels; tensor parallelism for latency; smaller or distilled models; shorter prompts and outputs; chunked prefill; and hardware with higher memory bandwidth. (→ 7.4)

**2. Give an overview of LLM inference optimization techniques.**
*Model-level*: quantization, distillation, pruning, smaller models, MoE. *Attention and KV*: FlashAttention, GQA/MQA/MLA, KV quantization, paged KV, prefix caching, sliding windows. *Decoding*: speculative decoding (draft models, Medusa, EAGLE, n-gram), constrained decoding. *System*: continuous batching, chunked prefill, PD disaggregation, kernel fusion, CUDA graphs, parallelism. *Application*: routing, caching, prompt compression, output caps.

**3. How do you choose GPUs for serving LLMs?**
Memory capacity decides whether the model + KV cache fits (80–192 GB on H100/H200/B200/MI300X vs 24–48 GB on L4/L40S/A10). Memory bandwidth decides decode speed. FLOPs (and FP8/FP4 support) decide prefill and batch throughput. Interconnect (NVLink) matters for tensor parallelism. Then weigh cost per token at your latency SLO, availability, and software support (CUDA vs ROCm). Benchmark with your model and traffic.

**4. Why are GPUs good at deep learning?**
Thousands of simple cores grouped into streaming multiprocessors (SMs) run the same instruction over many data elements in parallel (SIMT). Tensor Cores perform small matrix multiply-accumulates in low precision (FP16/BF16/FP8) at very high throughput. A memory hierarchy (registers → shared memory/L1 SRAM per SM → L2 → HBM) shapes performance: high-bandwidth HBM feeds the cores, and performance depends on keeping data in fast on-chip memory. Deep learning is mostly matrix multiplication, which maps perfectly onto this.

**5. What is a CUDA kernel, and what makes one fast?**
A kernel is a function launched on the GPU across a grid of thread blocks; each block runs on an SM, and threads within a block share fast shared memory and synchronize. Threads compute their indices to process different data elements. Performance comes from coalesced memory access, data reuse in shared memory (tiling), high occupancy, and minimizing HBM round trips; fusing operations into one kernel (as FlashAttention does) avoids writing intermediates to HBM. Triton lets you write such kernels in Python.

**6. How does a TPU differ from a GPU?**
A custom accelerator built around large systolic arrays (the MXU) that stream data through a grid of multiply-accumulate units, performing matrix multiplications with minimal memory traffic, in BF16 and lower precision. Each chip has HBM; chips connect via high-speed inter-chip interconnect into pods (thousands of chips) for large-scale parallelism. Software goes through the XLA compiler (JAX, TensorFlow, PyTorch/XLA), which compiles whole graphs for the hardware.

**7. What is Groq's LPU, and why is it fast?**
Groq's Language Processing Unit is a deterministic, compiler-scheduled processor that keeps model weights in large on-chip SRAM instead of external HBM, so memory bandwidth per chip is extremely high and latency predictable. Because each chip has limited SRAM, a large model is spread across many chips connected in a pipeline. Result: very fast per-user token generation (low latency), at the cost of many chips per model and less flexibility.

**8. How much GPU memory does a 70B model need for serving? Will one 80 GB card do?**
Weights: FP16 140 GB, FP8/INT8 70 GB, INT4 ~35–40 GB. KV cache (Llama-3-70B: 80 layers, 8 KV heads, head dim 128, FP16): 2·80·8·128·2 B ≈ 0.33 MB/token, so 8 users × 8k tokens ≈ 21 GB. Activations and runtime overhead: a few GB. In FP16 it doesn't fit (needs 2+ GPUs with tensor parallelism). In FP8 it barely fits weights with ~5–8 GB left for KV, which is too little for real concurrency. In INT4 (~38 GB) it fits with ~35 GB of room for KV cache. Production usually uses 2–4 GPUs, or FP8 on 141 GB H200s.

**9. Using roofline reasoning, what is the best-case tokens/s for a 70B model on one H100 at batch size 1?**
At batch 1, every token requires reading all weights once, so tokens/s ≤ memory bandwidth / model bytes. H100 SXM ≈ 3.35 TB/s. FP16 (140 GB) doesn't fit on one GPU; across 2 GPUs with TP the bound is ~6.7/140 ≈ 48 tok/s. FP8 (70 GB) on one GPU: 3.35/70 ≈ **48 tok/s** upper bound. INT4 (~35 GB): ≈ 95 tok/s. Real systems reach ~60–80% of the bound because of KV reads, kernel overheads and communication. Compute isn't the limit: 2 × 70B = 140 GFLOPs per token is tiny next to ~1000 TFLOPs.

**10. Data parallelism vs model parallelism: what's the difference?**
Data parallelism: every GPU holds a full model copy, processes a different slice of the batch, and gradients are averaged (all-reduce). Model parallelism: the model itself is split across GPUs, either within layers (tensor parallelism) or by layers (pipeline parallelism), when it doesn't fit on one device. Large training combines both, along with sharding (ZeRO/FSDP). (→ 4.5)

**11. How does tensor parallelism help with very large models?**
Splitting individual weight matrices across GPUs (Megatron style: column-split the first MLP matrix, row-split the second; split attention by heads), so each GPU computes part of each layer, followed by all-reduce. It lets models larger than one GPU's memory run, and cuts per-token latency because each GPU reads only its share of weights. Needs fast interconnect (NVLink), so it's usually kept within a node.

**12. How does pipeline parallelism work, and what are bubbles?**
Assigning consecutive groups of layers (stages) to different GPUs; activations pass from stage to stage. Micro-batching keeps all stages busy, but there are pipeline "bubbles" at the start and end of each batch (reduced by schedules like 1F1B and interleaving). Communication is point-to-point and light, so it works across nodes; for inference it increases capacity more than it reduces latency.

**13. What is mixed-precision training, and why use it?**
Doing most computation in 16-bit formats (BF16 or FP16), and FP8 on newer hardware, while keeping FP32 master weights and optimizer states for accurate updates. It roughly doubles throughput on Tensor Cores and halves activation memory. FP16 needs loss scaling to avoid gradient underflow; BF16 has FP32's exponent range and doesn't. (→ 4.4)

**14. How does continuous batching raise throughput?**
Static batching waits until every sequence in a batch finishes, so short requests idle while long ones complete and new requests queue. Continuous (iteration-level) batching re-forms the batch at every decode step: finished sequences leave and waiting requests join immediately. GPUs stay full, throughput rises several-fold, and queueing latency drops.

**15. How does speculative decoding speed up generation without changing outputs?**
A cheap drafter proposes k next tokens; the large target model verifies all k in one parallel forward pass (cheap, because decode is memory-bound and verification reuses the same weight read). Tokens are accepted with probability min(1, p_target/p_draft), and on the first rejection a corrected token is sampled from the residual distribution. The output distribution is exactly the target's; speedups of 2–3× when the drafter's acceptance rate is high. (→ 7.4)

**16. How does Medusa do speculative decoding without a separate draft model?**
Instead of a separate draft model, Medusa adds several extra decoding heads on top of the target model's last hidden state; head i predicts the token i+1 positions ahead. Their top candidates form a tree of possible continuations, verified in one forward pass with tree attention, and the longest accepted prefix is kept. The heads are cheap to train (backbone frozen or jointly fine-tuned) and avoid managing a second model.

**17. How does EAGLE draft tokens at the feature level?**
EAGLE drafts at the feature level: a small autoregressive head takes the target model's second-to-top-layer features plus the embedding of the next token (shifted by one step) and predicts the next feature vector, which the target's frozen LM head turns into draft tokens. Feature-level prediction is more regular than token-level, so acceptance rates are high. EAGLE-2 builds dynamic draft trees based on confidence; EAGLE-3 fuses features from multiple layers and trains with on-policy drafting for further gains.

**18. What is n-gram (prompt lookup) speculation?**
Also called prompt lookup decoding: find the most recent n tokens of the output elsewhere in the context (the prompt or earlier output) and propose the tokens that followed them there as the draft, then verify with the target model as in speculative decoding. No draft model needed. Very effective when outputs copy from inputs: code editing, summarization with quotes, RAG answers, document rewriting.

**19. How do you manage KV cache memory in a serving system?**
The stored keys and values of past tokens used during decoding (→ 7.3). Manage it with paged allocation (PagedAttention) to avoid fragmentation; admission control and preemption (swap or recompute) when memory runs out; prefix sharing; KV quantization; GQA/MLA models; limits on max context per request; sliding windows or eviction for very long sequences; and offloading cold blocks to CPU memory.

**20. Explain PagedAttention.**
vLLM's technique, inspired by OS virtual memory: the KV cache is split into fixed-size blocks (e.g. 16 tokens) stored non-contiguously, with a per-sequence block table mapping logical to physical blocks. Memory is allocated on demand, so there's almost no fragmentation or over-reservation (waste drops from ~60–80% to under 4%), batch sizes grow, and blocks can be shared copy-on-write across sequences with common prefixes or parallel samples.

**21. What is the GGUF format?**
llama.cpp's single-file model format: a header with key–value metadata (architecture, hyperparameters, tokenizer vocabulary, chat template) followed by tensor information and aligned tensor data, which can be memory-mapped for fast loading. It supports many quantization types, notably "k-quants" (e.g. Q4_K_M), which quantize weights in blocks with per-block scales and super-block scales, mixing precisions across tensors so sensitive layers keep more bits.

**22. How do you optimize LLMs for phones and edge devices?**
Small models (1–4B) or distilled task models; aggressive quantization (INT4, mixed precision); hardware-specific runtimes (Core ML, MLX, ExecuTorch, TFLite/LiteRT, ONNX Runtime, llama.cpp) using NPUs and GPUs; operator fusion; limited context length to bound KV memory; speculative decoding; memory mapping; caching; and hybrid cloud fallback for hard requests.

**23. How do FP16, BF16, INT8 and INT4 compare for quality and speed?**
Precision formats: FP16 and BF16 (16-bit floats; BF16 has a wider exponent range) are the baseline with negligible loss vs FP32. INT8/FP8 (8-bit) is near-lossless with good methods. INT4 is usually small loss with GPTQ/AWQ, more noticeable on reasoning, long context and small models. Below 4 bits, quality degrades quickly without QAT. Bigger models tolerate quantization better. (→ 7.5)

**24. How do you autoscale GPU inference?**
Scale on the right signals: queue depth, pending requests, KV cache utilization, tokens/s or latency SLO breaches, rather than CPU. Account for slow GPU node provisioning and model load times: keep warm pools, pre-pull images, cache weights on local NVMe, and scale predictively ahead of known peaks. Set min replicas for availability and max for cost; use Kubernetes with KEDA or custom controllers.

**25. How should load balancing work for LLM serving?**
Distributing requests across replicas to maximize throughput and meet latency SLOs. LLM-specific: balance by load signals (queue length, KV usage, in-flight tokens) rather than round-robin, since request costs vary hugely; prefix- or session-aware routing to reuse KV caches; routing to the right model or LoRA adapter; health checks and draining for failed or updating replicas.

**26. How do you serve several models with limited GPU memory?**
Options: dedicate GPUs per high-traffic model; co-locate small models on one GPU with memory limits (MIG partitioning on A100/H100, or MPS); multi-LoRA serving (one base model, many adapters); dynamic loading and unloading with LRU eviction for long-tail models (with cold-start cost); quantization to fit more; and capacity planning per model based on traffic.

**27. What is model sharding, and when do you need it?**
Splitting a model's parameters across multiple devices (tensor, pipeline or expert parallelism for inference; ZeRO/FSDP sharding for training). Use it when weights plus KV cache exceed one GPU's memory, or to reduce latency by spreading the per-token weight reads across more memory bandwidth.

**28. How do you queue and prioritize requests in an AI service?**
Put requests into queues by priority class (interactive vs batch, paid tiers); the scheduler admits work based on available KV memory and SLOs, favoring high priority while preventing starvation (aging, weighted fair queuing per tenant); allow preemption of low-priority sequences; set per-tenant concurrency limits; and shed load or return 429 with retry hints when queues exceed limits.

**29. Self-hosting vs API: how do the costs compare?**
APIs: no upfront cost or ops, pay per token, frontier models, elastic scaling; expensive at high steady volume and less control over data and versions. Self-hosted: GPU costs (often $2–4+/hour per H100 equivalent) whether busy or idle plus engineering and ops effort; cheaper per token at high, steady utilization, full data control, customization. Break-even depends on utilization: low or spiky traffic favors APIs; high steady traffic with open models good enough favors self-hosting.

**30. How do you reduce cold-start latency for serverless model deployments?**
Keep a minimum of warm instances; cache model weights on fast local storage or use pre-baked images; use fast-loading formats (safetensors, memory mapping) and parallel loading; snapshot and restore GPU state where supported; use smaller or quantized models; predictively scale before demand; and route to always-on capacity for latency-critical paths.

**31. Where can caching remove redundant computation in inference?**
Prefix/KV caching across requests sharing prompt prefixes (system prompts, documents, conversation history); response caching for identical requests; semantic caching for similar requests; embedding caching; caching intermediate results in multi-step pipelines; and keeping hot models loaded in GPU memory instead of reloading.

**32. Synchronous vs asynchronous inference: when do you use each?**
Synchronous: the client waits for the response (often streamed); use for interactive chat, autocomplete, and voice. Asynchronous: requests go into a queue, are processed in the background, and results are delivered by callback, polling or storage; use for long or batch jobs (document processing, evals, summarizing thousands of files), where it allows batching, higher utilization and cheaper batch APIs.

**33. How do FSDP and DeepSpeed ZeRO compare?**
Both shard parameters, gradients and optimizer states across data-parallel workers, gathering full parameters layer by layer just in time for compute. FSDP is PyTorch-native (FSDP2 uses per-parameter DTensor sharding) and is conceptually equivalent to ZeRO stage 3. DeepSpeed ZeRO offers selectable stages (1: optimizer states, 2: + gradients, 3: + parameters) plus extras like CPU/NVMe offload (ZeRO-Offload/Infinity) in a separate library. Choice is mostly ecosystem preference.

**34. How do TTFT, TPOT and throughput trade off against each other?**
TTFT: time to first token (queueing + prefill). TPOT (or inter-token latency): average time per subsequent token. Throughput: total tokens/s (or requests/s) across all users. Larger batches raise throughput but increase TPOT (each step does more work) and can increase TTFT (queueing, prefill contention). Chunked prefill, disaggregation and SLO-aware scheduling manage the trade-off; pick an operating point that maximizes goodput (requests meeting SLOs).

**35. How do you monitor and profile an inference deployment?**
Engine metrics (TTFT, ITL, end-to-end latency histograms, tokens/s, batch size, queue length, KV cache utilization, preemptions, prefix-cache hit rate) exported to Prometheus/Grafana; GPU metrics via DCGM (utilization, memory, SM activity, power); request tracing; and for deep profiling, PyTorch profiler or Nsight Systems/Compute to find slow kernels or communication bottlenecks. Alert on SLO breaches.

**36. How do you route requests to models based on difficulty and cost?**
Directing each request to the most appropriate model or deployment. Approaches: rules (by endpoint, tenant, input length), a classifier or small LLM that predicts difficulty, learned routers trained on which model succeeds (e.g. RouteLLM-style), or cascades (try a cheap model, escalate if confidence or validation fails). Track quality and cost per route, and keep fallbacks.

## 20.5 Retrieval and RAG


**1. What problem does retrieval-augmented generation solve?**
Retrieving relevant documents at query time and putting them in the prompt so the model answers from them. It provides fresh, private and citable knowledge without retraining, reduces hallucination, supports access control, and makes deletion and updates easy. (→ Part 9)

**2. Sketch the architecture of a minimal RAG system.**
Offline: load documents → parse → chunk → embed → store in a vector index with metadata. Online: embed the query → retrieve top-k similar chunks → build a prompt with the chunks and question → LLM generates an answer with citations. (→ 9.2)

**3. List the components of a RAG pipeline from ingestion to answer.**
Document loaders and parsers, chunker, embedding model, vector store (plus keyword index for hybrid), retriever (filters, top-k), reranker, prompt builder, LLM, citation/post-processing and guardrails, and evaluation and monitoring.

**4. How do you choose a chunking strategy and chunk size?**
Fixed-size with overlap, recursive (split on headings → paragraphs → sentences), semantic (split where embedding similarity drops), document-aware (code by function, tables whole) and parent-child. Choose empirically: start around 300–800 tokens with 10–20% overlap, then tune on retrieval recall@k and answer quality for your documents and query types. Small chunks are precise but lose context; large chunks dilute embeddings and cost tokens. (→ 9.3)

**5. Compare fixed-size, recursive and semantic chunking.**
*Fixed-size*: simple, fast, predictable; cuts mid-sentence or mid-idea. *Recursive*: splits on natural separators in priority order until under the size limit; keeps structure; a solid default. *Semantic*: embeds sentences and starts a new chunk when similarity drops; topic-coherent chunks but slower and variable in size, and gains over recursive are often modest.

**6. What is contextual retrieval, and why does it help?**
An Anthropic technique: before embedding, an LLM writes a short blurb situating each chunk in its document ("This chunk is from ACME's Q2 2023 10-K, discussing revenue…") and prepends it. Applied to both embeddings and BM25 indexes, it fixes chunks that lose meaning out of context; Anthropic reported large reductions in retrieval failures, more with reranking. Prompt caching keeps the cost manageable.

**7. How does an embedding model turn a passage into a vector?**
Transformer encoders (or decoder-based embedders) that map text to a fixed-length vector. Tokens pass through the model, then are pooled (mean, CLS or last token) and usually normalized. They're trained contrastively so related texts land close together. (→ 3.2)

**8. What criteria do you use to pick an embedding model for RAG?**
Shortlist from MTEB (retrieval scores), then evaluate on your own queries and documents with recall@k. Consider language coverage, domain fit, max input length, dimensionality and storage, latency and cost, hosting constraints (API vs self-hosted), and Matryoshka or quantization support.

**9. What makes a RAG system agentic?**
The LLM controls retrieval as a tool: it decides whether to retrieve, writes and rewrites queries, picks sources (vector DB, SQL, web), reads results, and iterates until it has enough evidence. It handles multi-hop and ambiguous questions better than one-shot retrieval, at higher latency and cost. (→ 9.6)

**10. How does BM25 score documents?**
A sparse lexical ranking function. Score = Σ over query terms of IDF(term) × a saturating term-frequency factor normalized by document length (parameters k₁ ≈ 1.2–2 for saturation, b ≈ 0.75 for length normalization). Excellent for exact terms, IDs and rare words; misses synonyms. (→ 9.4)

**11. Why combine keyword search with vector search?**
Running dense (embedding) and sparse (BM25) retrieval and fusing the results, often with Reciprocal Rank Fusion. Dense handles paraphrase; sparse handles exact matches like product codes, names and error messages. Together they're more robust than either alone.

**12. Why add a reranking stage after retrieval?**
A second stage that rescores a broad candidate set (top 50–100) with a more accurate but slower model, typically a cross-encoder that reads the query and document together, and keeps the top few. It usually gives the biggest quality gain per unit of effort after fixing parsing and chunking.

**13. How does ColBERT's late-interaction scoring work?**
ColBERT stores one embedding *per token* of each document. At query time each query token finds its maximum similarity to any document token (MaxSim), and these maxima are summed into the score. It captures fine-grained matching closer to a cross-encoder while document embeddings are still precomputed. Cost: much larger indexes (compression schemes like PLAID help).

**14. Compare cross-encoder, late-interaction and LLM-based rerankers.**
*Cross-encoder*: joint encoding of query+doc, highly accurate, cost scales with candidates (fine for ~100). *ColBERT*: late interaction, precomputable, faster, slightly less accurate, big storage. *LLM rerankers* (pointwise, pairwise or listwise prompting): best at nuanced relevance and instructions, but slow and expensive; use on small candidate sets or distill into a cross-encoder.

**15. How would you answer questions that need evidence from several documents?**
Decompose the question into sub-questions; retrieve iteratively, using facts from the first hop to form the next query; use agentic RAG loops; build knowledge graphs for entity links (GraphRAG); increase k with reranking; and ask the model to reason over evidence from several sources with citations for each step.

**16. How does lost-in-the-middle affect RAG prompts?**
When many chunks are stuffed into the prompt, the model under-uses chunks in the middle. Fix by reranking and sending fewer chunks, placing the most relevant at the start or end, and deduplicating.

**17. How do you measure RAG quality? Define faithfulness, relevance, context precision and context recall.**
Evaluate retrieval and generation separately. *Faithfulness*: every claim in the answer is supported by the retrieved context. *Answer relevance*: the answer addresses the question. *Context precision*: how much of the retrieved context is relevant (and ranked high). *Context recall*: whether the retrieved context contains everything needed for the reference answer. Also measure retrieval recall@k/MRR/nDCG with labeled evidence, plus end-to-end correctness. (→ 9.7)

**18. How does Self-RAG decide when to retrieve?**
Self-RAG fine-tunes a model to emit special reflection tokens: whether retrieval is needed, whether each retrieved passage is relevant, whether its output is supported, and how useful the answer is. At inference it retrieves only when it predicts "retrieve", generates candidates per passage, and uses its own critique tokens to pick the best.

**19. What is GraphRAG, and when is it worth building?**
Microsoft's approach: use an LLM to extract entities and relationships into a knowledge graph, cluster it into communities, and pre-generate community summaries. Queries are answered locally (entity neighborhoods) or globally (map-reduce over community summaries). Use it for corpus-wide questions ("main themes across these reports") and multi-hop relational questions; it's costly to build and update.

**20. What is vectorless RAG?**
Retrieval without embeddings: the LLM navigates the document's structure, e.g. a table-of-contents tree with section summaries, reading summaries and descending to the relevant sections ("search by reading"), then answering from the full text with section citations. Related vectorless methods include keyword search, text-to-SQL over structured data, and agentic file search (how coding agents explore repos with grep and file reads). Good for long structured documents where chunking breaks logic; slower and costlier per query.

**21. How do you bring tables and SQL databases into a RAG system?**
For databases: text-to-SQL with schema descriptions, example queries, read-only views and query validation. For tables in documents: parse them with layout-aware tools, keep them whole as Markdown/HTML, add a summary for embedding, and keep row/column headers. Route numeric and aggregation questions to SQL rather than vector search.

**22. What are the usual ways RAG fails, and how do you debug them?**
Bad parsing, poor chunk boundaries, vocabulary mismatch, wrong top-k, noisy context, model ignoring context, stale index, and missing ACL filters. Debug stage by stage: for a failing query, check whether the answer exists in the corpus, whether it was parsed correctly, whether it was retrieved (and at what rank), whether it survived reranking, and whether the model used it. (→ 9.8)

**23. How do you keep a RAG index fresh as documents change?**
Incremental ingestion via change feeds or webhooks; stable document IDs so updated docs replace old chunks (upsert) and deleted docs are removed; content hashes to skip unchanged docs; timestamps as metadata with recency boosting; and monitoring of index lag.

**24. How do you make a RAG pipeline fast?**
Faster embedding models (or cached query embeddings), well-tuned ANN parameters, smaller candidate sets for reranking or a lighter reranker, parallel retrieval across sources, prompt caching for static parts, fewer and shorter chunks, a smaller or faster generation model, streaming, and semantic caching for frequent questions.

**25. What does metadata filtering add to retrieval?**
Restricting search with structured attributes (source, date, product, language, department, user permissions) before or during vector search. It improves precision, enforces access control and enables time-scoped queries. Filters can be extracted from the query by an LLM.

**26. RAG or fine-tuning: how do you choose?**
RAG for knowledge: changing, private or large corpora, with citations and access control. Fine-tuning for behavior: format, tone, domain style, specialized tasks, or lower latency and cost via a smaller model. They combine well: fine-tune a model to use retrieved context better. (→ 6.1)

**27. Context windows keep growing. When do you still need RAG?**
Long context fits small, stable corpora, whole-document reasoning, and prototypes. RAG wins when the corpus exceeds the window, when cost and latency per query matter, when data changes often, when you need per-user permissions, and when you want citations. Often combined: retrieve a few large relevant documents and give them in full.

**28. Explain query rewriting techniques such as HyDE, decomposition and step-back prompting.**
Rewriting the query before retrieval. *HyDE*: generate a hypothetical answer and embed that, matching answer-like documents. *Decomposition*: split complex questions into sub-queries. *Step-back*: generate a more general question to retrieve background principles. Also conversational rewriting to standalone queries and multi-query expansion.

**29. How do you add reliable citations to RAG answers?**
Give each chunk an ID with source metadata in the prompt, instruct the model to cite IDs after each claim, then map IDs to links or page numbers in the UI. Verify citations post hoc (does the cited chunk support the claim?) and drop or flag unsupported ones. Some APIs offer built-in citation features.

**30. How do you scale RAG to millions of documents?**
Distributed ingestion with queues and batch embedding; sharded vector indexes (HNSW per shard, or IVF-PQ / DiskANN for memory efficiency); vector compression (PQ, int8, binary, Matryoshka truncation); metadata partitioning (per tenant, per source); hybrid search; caching; and horizontal scaling of query services. Monitor recall as you compress.

**31. How does parent-child (small-to-big) chunking work?**
Index small child chunks (precise embeddings) but return their larger parent section to the LLM (enough context). It separates the retrieval unit from the generation unit, fixing the small-vs-large chunk trade-off.

**32. Scenario: the right passage is in the prompt, but the answer is still wrong. What now?**
Confirm the right chunk is actually in the final prompt. Then: stronger grounding instructions with permission to say "not found"; fewer, reranked chunks to reduce noise; put the key chunk at the edges; require citations; lower temperature; add a faithfulness check that regenerates or flags unsupported claims; try a stronger model.

**33. Scenario: overlapping chunks fill results with near-duplicates. How do you fix it?**
Reduce overlap; merge adjacent retrieved chunks from the same document; deduplicate by chunk ID ranges or near-duplicate detection (embedding similarity or MinHash); use Maximal Marginal Relevance (MMR) to balance relevance and diversity; or switch to parent-child retrieval.

**34. Scenario: retrieval slows down as the corpus grows. How do you speed it up?**
Profile which stage is slow. Tune ANN parameters (lower efSearch/nprobe within recall targets); use quantized vectors; add metadata pre-filtering to shrink the search space; shard and replicate; cache query embeddings and frequent results; use a lighter reranker on fewer candidates; and run retrieval stages in parallel.

**35. Scenario: search returns the same content several times. How do you dedupe?**
Deduplicate at ingestion (exact hashes, MinHash/LSH for near-duplicates, canonical document versions) and at query time (collapse results with the same doc ID or high embedding similarity; MMR). Fix upstream causes like the same document synced from several sources.

**36. Scenario: employees must only see documents they're allowed to see. How do you enforce that?**
Store ACL metadata (allowed users/groups) on every chunk, synced from the source system; resolve the user's groups at query time; filter inside the vector search (pre-filtering), never after the LLM has seen the text; partition indexes per tenant for strong isolation; re-sync permission changes quickly; avoid caching answers across users; and audit log access.

**37. Scenario: retrieval misses queries full of domain jargon. What do you change?**
Add hybrid search with BM25 for exact terms; expand queries with a domain glossary or acronym map; fine-tune the embedding model on domain query–document pairs; use contextual chunk headers; and use a reranker fine-tuned on the domain.

**38. Scenario: your text-only RAG must now handle images and tables. How do you extend it?**
Parse tables into Markdown/HTML with summaries; caption images and charts with a vision-language model and index the captions; or use multimodal embeddings (CLIP-style) or page-image retrieval (ColPali); store references to the original image so the answering model (a VLM) can see it at generation time.

**39. Scenario: documents change often and old versions still matter. How do you version the knowledge base?**
Version documents with IDs, version numbers and effective dates in metadata; keep old versions queryable for "as of" questions or mark them superseded; filter to the latest by default; use blue-green index builds for embedding-model changes; and log which version each answer cited for auditability.

**40. Scenario: questions that need two or more hops fail. How do you fix them?**
Query decomposition, iterative/agentic retrieval where each hop's findings refine the next query, entity linking or a knowledge graph, larger candidate sets with reranking, and evaluation on a dedicated multi-hop test set.

**41. Scenario: two sources give conflicting answers. How should the system resolve it?**
Add authority and recency metadata (official policy > wiki > chat logs; newest effective date wins); rank by them; instruct the model to surface conflicts with sources and dates rather than silently pick one; dedupe and retire stale content; and report conflicts to content owners.

**42. Scenario: users keep getting stale answers. How do you keep RAG current?**
Incremental sync with low lag, deletion handling, recency metadata and boosting, expiry dates on time-sensitive content, cache invalidation tied to document updates, and monitoring that compares answers with the latest sources.

**43. Scenario: PDFs with tables and multi-column layouts parse badly. What do you do?**
Use layout-aware parsers (e.g. Docling, Unstructured, PyMuPDF with layout analysis, Azure Document Intelligence, LlamaParse) or VLM-based parsing that reads page images; handle multi-column order, headers and footers; extract tables as structured Markdown; OCR scanned pages; and evaluate parsing quality on a sample of hard documents before tuning anything downstream.

## 20.6 Embeddings and Vector Search


**1. Why are embeddings so central to AI engineering?**
Fixed-length vectors that encode meaning, produced by embedding models, so similar items are close in vector space. They power semantic search, RAG, recommendations, clustering, deduplication, classification and caching.

**2. What happens inside an embedding model when it encodes a sentence?**
Tokenize the text, run it through a transformer encoder to get contextual token vectors, pool them into one vector (mean, CLS or last-token pooling), optionally project and L2-normalize. The model is trained so that relevant query–document pairs score higher than irrelevant ones.

**3. How does contrastive training produce good embeddings?**
Training that pulls positive pairs together and pushes negatives apart. For text embeddings: (query, relevant passage) pairs with the InfoNCE loss, using other passages in the batch as negatives plus mined hard negatives. Large batches and hard negatives are key to quality. CLIP applies the same idea to image–text pairs.

**4. Sparse vs dense vectors: when does each shine?**
Sparse: vocabulary-sized vectors with mostly zeros, where each dimension is a term (BM25, TF-IDF, or learned sparse like SPLADE); interpretable and great at exact matches. Dense: a few hundred to a few thousand non-zero dimensions with no direct interpretation; capture semantics and paraphrase. Hybrid search uses both.

**5. Compare cosine similarity, dot product and Euclidean distance for search.**
Cosine = a·b / (‖a‖‖b‖), angle only. Dot product = a·b, includes magnitude. Euclidean = ‖a − b‖. For L2-normalized vectors all three give the same ranking (‖a−b‖² = 2 − 2·cos). Use the metric the embedding model was trained with.

**6. What does a vector database do that a regular database doesn't?**
A system optimized to store vectors and run fast approximate nearest-neighbor search by similarity, usually with metadata filtering, hybrid search, sharding and replication. Traditional databases index exact values for equality and range queries; vector DBs answer "what's most similar?" Many traditional databases now add vector indexes (pgvector, Elasticsearch, MongoDB).

**7. How does approximate nearest-neighbor search trade accuracy for speed?**
Exact search compares the query with every vector (O(N)). ANN builds an index that searches only a promising subset: graphs (HNSW: greedy walk through neighbors), clustering (IVF: search the nearest clusters), quantization (PQ: compress vectors for fast approximate distances), or hashing (LSH). It trades a little recall for orders-of-magnitude speedups.

**8. HNSW, IVF or a flat index: how do you choose, and what does extra recall cost?**
*Flat*: exact, perfect recall, linear cost; fine up to ~100k–1M vectors or for offline evaluation. *HNSW*: multi-layer graph; high recall at low latency; memory-hungry (vectors plus links); slow builds and costly deletes. *IVF* (often with PQ): k-means partitions; lower memory, good for very large sets; recall depends on nprobe. Recall is bought with latency: raising HNSW efSearch or IVF nprobe raises recall with diminishing returns (e.g. 95%→99% can cost 2–4× latency). Benchmark on your data and pick the cheapest setting that meets the recall target.

**9. How does an embedding cache work, and when does it pay off?**
Store computed embeddings keyed by a hash of (model name/version, normalized text) in Redis or a database. Before calling the embedding model, look up the key; on a hit, reuse the vector. It saves cost and latency for repeated queries and unchanged documents during re-ingestion. Invalidate when the model changes.

**10. How do you pick an embedding model for a given use case?**
Shortlist from MTEB for your task type (retrieval vs classification vs clustering); evaluate on your own query–document pairs (recall@k, nDCG); check languages, domain, max sequence length, dimensionality and storage cost, latency, price, hosting (API vs self-hosted), licensing, and support for Matryoshka truncation or quantization.

**11. How does vector dimensionality affect quality and cost?**
The vector length (e.g. 384, 768, 1024, 3072). Higher dimensions can capture more nuance but cost more storage (N × d × bytes), memory and search time. Gains often flatten; Matryoshka models let you truncate (e.g. 3072 → 512) with small quality loss. Measure the quality–cost curve on your data.

**12. What do you have to do when you upgrade to a new embedding model?**
Vectors from different models aren't comparable, so never mix them in one index. Re-embed the corpus with the new model into a new index, evaluate it on a fixed query set, run both in parallel (shadow or A/B), then switch atomically (blue-green) and keep the old index for rollback. Store the model version with every vector.

**13. What are multimodal embeddings, and how are they trained?**
Embeddings that place different modalities (text, images, audio, video) in a shared space so you can search across them, e.g. text → image. Generated by contrastive training on paired data (CLIP, SigLIP for image–text; CLAP for audio–text), with separate encoders per modality projected to a common space.

**14. How do you serve many tenants from one vector database safely?**
Options: a shared index with a tenant_id metadata filter enforced on every query (efficient, but isolation depends on correct filtering); namespaces or partitions per tenant; or separate collections or indexes per tenant (strongest isolation, more overhead). Choose by isolation needs, tenant count and size skew. Enforce tenant scoping server-side, never trusting the client.

**15. How does quantizing embeddings save storage, and what does it cost?**
Storing vectors at lower precision: float32 → float16 (2×), int8 scalar quantization (4×), binary (32×), or product quantization (often 16–64×). Search runs on compressed vectors, often followed by rescoring the top candidates with full-precision vectors to recover accuracy.

**16. How do you evaluate an embedding model?**
Public: MTEB (retrieval, STS, classification, clustering, reranking). Private, which matters more: a labeled set of real queries with relevant documents; measure recall@k, MRR and nDCG; check failure categories (short queries, jargon, multilingual); and compare end-to-end RAG answer quality, latency and cost.

**17. What role does metadata play in a vector store?**
Attributes stored with each vector (source, date, author, tenant, permissions, type, language). They enable filtered search, access control, recency boosting, faceting, deduplication, citation display and deletion by source.

**18. How do you search over billions of vectors?**
Compression (PQ, int8, binary) to fit in memory; disk-based indexes (DiskANN, SPANN) or IVF-PQ; sharding across machines with scatter-gather queries; replication for throughput; GPU-accelerated search (FAISS GPU, CAGRA); partitioning by metadata to search subsets; and a two-stage approach with coarse compressed search then exact rescoring.

**19. How does hybrid keyword-plus-vector search work?**
Running BM25 (or SPLADE) and dense vector search together and fusing scores, via Reciprocal Rank Fusion or weighted normalized scores. It captures both exact-term matches and semantic similarity, and typically beats either alone on real-world queries. (→ 9.4)

**20. How do you fine-tune an embedding model for your domain?**
Collect (query, relevant passage) pairs from logs, click data, or LLM-generated questions per chunk; mine hard negatives (BM25 or current-model near-misses that aren't relevant); train with contrastive loss (e.g. Multiple Negatives Ranking Loss in sentence-transformers); evaluate recall@k against the base model on held-out queries; then re-embed the corpus.

**21. Scenario: the vector index uses too much RAM. How do you shrink it?**
Quantize vectors (int8, binary or PQ with rescoring); truncate dimensions with a Matryoshka model; switch from HNSW to IVF-PQ or a disk-based index; deduplicate chunks; remove stale data; store raw text and metadata elsewhere; and tune HNSW's M parameter.

**22. Scenario: the vector store falls over at a few million vectors. How do you scale it?**
Identify whether it's memory, CPU or ingestion. Then use an ANN index (not flat), shard horizontally, add replicas for query throughput, batch inserts and build indexes offline, compress vectors, use metadata partitioning, or move to a managed or distributed engine (Milvus, Qdrant cluster, Vespa, OpenSearch).

**23. Scenario: a new embedding model outputs a different dimension from production. How do you migrate?**
You can't mix them, so build a new index with the new model's vectors, back-fill by re-embedding all documents (batch job), dual-write new documents to both indexes during migration, evaluate, then cut over and retire the old index. Projection/adapter mappings between spaces exist but lose quality; use them only as a temporary bridge.

**24. Scenario: results have high similarity scores but are irrelevant. What's going on, and how do you fix it?**
Similarity scores are relative, not calibrated. Check for chunk problems (boilerplate-heavy chunks match everything), query/document asymmetry (use the model's query/passage prefixes or instructions), and model–domain mismatch. Then: add a reranker, hybrid search, metadata filters, better chunking, a domain-tuned embedding model, and thresholds calibrated on labeled data.

**25. Scenario: search quality collapsed right after an embedding model rollout. What do you do?**
Roll back to the previous model and index immediately. Then check for mixed vector spaces (queries embedded with the new model against documents embedded with the old), wrong normalization or prefixes, or a truncated re-index. Redeploy only after offline evaluation and shadow testing, with a blue-green index cutover.

**26. Scenario: one- and two-word queries return poor results. How do you improve them?**
Short queries lack context. Use hybrid search (BM25 helps on keywords); expand queries with an LLM or synonyms; HyDE; use personalization or session context; add autocomplete and query suggestions; fine-tune the embedding model on short real queries; and rerank.

## 20.7 Agents and Tool Use


**1. What separates an agent from a single LLM call?**
An agent runs the LLM in a loop with tools: it decides the next action, calls a tool, observes the result, and continues until the goal is met. A simple LLM call is one input → one output with no actions, no state and no feedback. Agents handle open-ended multi-step tasks but cost more and fail in more ways. (→ Part 10)

**2. How do agents remember things beyond one call?**
How an agent keeps information beyond one call: *working memory* (the context window: task, recent steps, tool results), *summarized memory* (compacted history), *long-term memory* (a store of facts, past episodes and preferences retrieved when relevant), and *procedural memory* (saved skills and playbooks). Design choices: what to write, when to read, how to expire it, and who can see it. (→ 10.6)

**3. What is harness engineering?**
Building the code layer around a model that makes it work as a product: prompt and context assembly, tool definitions and execution, memory management, the agent loop and stop conditions, error handling and retries, input/output validation and guardrails, permissions and sandboxing, and evaluation and tracing. Same model, different harness → very different results.

**4. In a coding agent, which matters more: the model or the harness around it?**
Both, and they multiply. The model sets the ceiling on reasoning, code quality and tool use. The harness decides whether that capability is realized: good tools (file edit, search, shell, tests), context management (what files to read, compaction), permission and sandboxing, verification loops (run tests, read errors), and planning aids. Benchmarks show the same model swinging widely across scaffolds. A strong answer: model quality is necessary, the harness is what turns it into reliable task completion.

**5. Explain the ReAct loop for agents.**
A loop of Thought → Action → Observation: the model reasons about the next step, emits a tool call, receives the result, and reasons again, until it outputs a final answer. Simple, general and debuggable via the trace; weak spots are long horizons, loops and error compounding. (→ 10.3)

**6. How does a plan-and-execute agent work, and why use one?**
A planner LLM writes a multi-step plan up front; an executor (often a cheaper model or a ReAct loop) carries out each step; the planner re-plans on failures or new information. Benefits: better long-horizon coherence, fewer expensive planner calls, and an inspectable plan for human approval.

**7. How does function calling let a model act on the world?**
The model is given tool definitions (name, description, JSON-Schema parameters) and can output a structured call instead of text. Application code executes it and returns the result as a message. This lets the model act on the world (search, query databases, call APIs, run code), which is the basis of agents. The model never executes anything itself.

**8. Structured output vs function calling: how do they differ?**
Structured output forces the model's *final response* to match a schema (e.g. extraction into JSON). Function calling lets the model *choose* whether and which tool to invoke, with arguments matching that tool's schema, then continue after the result. Under the hood both use schema-constrained generation; the difference is intent and control flow.

**9. What makes a tool definition good for an agent?**
Few, well-scoped tools with distinct purposes; clear names; descriptions written for the model (what it does, when to use it, examples, units, limits); strict parameter schemas with enums and required fields; concise, high-signal results (pagination, truncation); actionable error messages; idempotency where possible; and confirmation or permission gates for destructive actions. Test tool selection with evals. (→ 10.4)

**10. How does an agent decide whether to use a tool or answer directly?**
The model chooses based on training and the prompt: tool descriptions, instructions ("always look up order status; never guess"), and its uncertainty. You shape it with explicit policies in the system prompt, `tool_choice` settings (auto, required, specific tool), few-shot examples, and evals that catch both unnecessary calls and missed calls.

**11. Single agent vs multi-agent: what's the difference?**
A single agent uses one loop and context with all tools. Multi-agent systems split work across agents with separate prompts, tools and context windows (orchestrator–workers, pipelines, debate). Multi-agent adds parallelism and context isolation but costs more tokens and adds coordination failures.

**12. When does a multi-agent design hurt more than it helps?**
They break down when subtasks are tightly coupled and need shared context (agents make conflicting assumptions), when handoffs lose information, when errors propagate between agents, and when token costs multiply. A single agent is better for sequential, interdependent work like most coding tasks. Multi-agent shines for parallelizable breadth work (research across many sources) and when context isolation helps.

**13. What is the Model Context Protocol, and what does it standardize?**
Model Context Protocol: an open protocol (introduced by Anthropic in 2024) for connecting AI applications to tools and data. A host app runs MCP clients that connect to MCP servers exposing **tools**, **resources** and **prompts** over JSON-RPC (stdio locally, streamable HTTP remotely, OAuth for auth). Build an integration once, use it in any MCP-compatible client. (→ 10.5)

**14. How does MCP relate to plain function calling?**
Function calling is a model-API feature: you define tool schemas in each request and execute calls in your own code. MCP is a protocol layer above it: tools live in reusable, separately deployed servers with discovery, standard transport and auth, plus resources and prompts. The host still uses function calling under the hood to let the model invoke MCP tools.

**15. What are subagents, and why spawn them?**
Child agents spawned by a main agent to handle a focused subtask with their own fresh context window, instructions and tool set, returning a condensed result. Benefits: context isolation (the main context stays clean), parallelism and specialization. Costs: extra tokens and the risk of lost context in the handoff.

**16. Describe the kinds of memory an agent can have.**
*Short-term/working*: the current context window. *Long-term semantic*: durable facts (user preferences, domain knowledge) in a database or files. *Episodic*: records of past interactions and outcomes, retrieved by similarity to inform new tasks. *Procedural*: learned skills, playbooks and tools.

**17. How should an agent recover from tool failures and errors?**
Return tool errors to the model as informative messages so it can retry differently; retries with backoff for transient failures; schema validation of tool arguments; checkpoints so long tasks resume instead of restarting; fallbacks (alternate tools or models); step and cost budgets; escalation to a human when stuck; and logging full traces for debugging.

**18. What is the agent loop, and what stops it?**
The cycle: call the model → if it requested tools, run them and append results → repeat. It stops when the model returns a final answer without tool calls, a completion tool is called, a verifier confirms the goal, or a guard trips (max steps, cost or time budget, loop detection, error threshold).

**19. What is context engineering?**
Deciding what goes into the model's context window at each step: system instructions, tool definitions, retrieved knowledge, memory, conversation history and tool results. Good practice: keep only high-signal tokens, put stable content first (for caching), compact or offload old content, retrieve just-in-time, and isolate subtasks in subagents. Context quality often matters more than prompt wording. (→ 8.2)

**20. How does context compaction keep long agent runs going?**
When the context nears its limit, the harness replaces older content with a summary that keeps decisions, open tasks, key facts and file paths, and drops raw tool outputs and resolved detail. Variants: clearing old tool results, rolling summaries, or writing notes to external files the agent can re-read. Risk: losing details the agent later needs, so summaries must be structured and tested.

**21. What is loop engineering?**
Designing the agent's repeat cycle so it keeps making progress and stops at the right time: step budgets, a machine-checkable definition of done, what state carries between turns, verification before exit (code checks the agent's "done" claim), and specific feedback on failure. It targets failure modes like endless loops, repetition, forgetting, drift, false success and runaway cost.

**22. What is graph engineering for AI systems?**
Building an AI system as an explicit graph: nodes are small single-purpose functions (call a model, tool, DB or plain code) that read and update shared state; edges, including conditional ones decided by code, determine what runs next. Adds safe cycles with hard limits, checkpointing for resume, and human-approval pauses. LangGraph is the common framework for it.

**23. How do agents talk to tools and to each other?**
Patterns: direct messaging, centralized orchestration (all messages through a coordinator), publish–subscribe broadcast, and shared memory (blackboard). Protocols: MCP for agent-to-tool/data connections, A2A (Agent2Agent) for agent-to-agent communication across vendors (both now under the Linux Foundation), plus plain HTTP/REST and message queues (Kafka, RabbitMQ) for async work.

**24. What are agent skills, and how do they save context?**
Packaged, reusable capabilities for agents (introduced by Anthropic): a folder with a `SKILL.md` (name, description, instructions) plus optional scripts and resources. Only the short description is loaded into context by default; the full instructions and files load on demand when the task matches (progressive disclosure). This lets an agent carry many specialized procedures without bloating context.

**25. How do you test and evaluate agents?**
Sandboxed, resettable environments with realistic tasks; outcome graders (final state correct, tests pass); trajectory checks (right tools, policy compliance, step count, cost); many trials per task to measure reliability (pass@k and pass^k); simulated users for conversational agents; regression suites in CI; and human review of sampled traces. (→ 10.9)

**26. What security risks come with agents, and how do you reduce them?**
Prompt injection (direct and indirect), data exfiltration, excessive permissions, destructive actions, tool poisoning or malicious MCP servers, credential leakage, runaway cost, and unsafe code execution. Mitigate with least-privilege scoped credentials, sandboxes, allow-lists, human approval for irreversible or high-impact actions, isolating untrusted content, output and egress filtering, rate and budget limits, and audit logs.

**27. An agent reads untrusted web or email content and can call tools. How do you stop injection and data exfiltration?**
Assume injected instructions will sometimes succeed and limit what they can do. Treat fetched content as data (delimit, label, never follow embedded instructions); separate privileged and quarantined contexts (a quarantined model reads untrusted text and returns only structured data); restrict egress (no arbitrary URLs, no sending data to recipients from untrusted content); require confirmation for sends, payments and deletes; keep secrets out of the context; and break the "lethal trifecta" of private data + untrusted content + external communication in a single agent.

**28. Reactive vs proactive agents: what's the difference?**
Reactive agents act only when prompted by a user or event. Proactive agents run on schedules or monitor triggers and take initiative (e.g. watching an inbox and drafting replies, alerting on anomalies). Proactive agents need stronger guardrails, permissioning and notification design, since no human starts each action.

**29. How do you keep token costs under control in long agent runs?**
Per-task token and cost budgets; context compaction and clearing old tool outputs; concise tool results; prompt caching for stable prefixes; cheaper models for routine steps and subagents; avoiding redundant tool calls; caching tool results; early termination when stuck; and tracking cost per task in observability.

**30. When should a human be in the loop, and how do you implement it?**
Pausing the agent for human approval, input or review at defined points. Needed for irreversible or high-impact actions (payments, deletions, sending external communications, production changes), low-confidence decisions, regulated domains, and early deployment while trust is being built. Implement with interrupt/resume and durable state.

**31. How do you stop an agent from taking harmful actions?**
Enforce policy in the tool layer, not just the prompt: allow-lists, parameter validation, rate limits, spending caps, dry-run modes, scoped credentials, approval gates for dangerous operations, sandboxed execution, and input/output classifiers. Log every action for audit.

**32. How does self-reflection improve an agent?**
The agent critiques its own output or trajectory (did the tests pass? does this answer the question?) and revises, either within a task (self-refine) or across attempts (Reflexion stores lessons from failures in memory). Most effective when grounded in external feedback such as test results or tool errors; pure self-critique can be overconfident.

**33. Code-writing agents vs tool-calling agents: what are the trade-offs?**
Tool-calling agents emit one structured call per step from a fixed menu. Code-generating agents (e.g. CodeAct, smolagents) write programs that call tools, use loops and variables, and combine several actions in one step. Code is more expressive and token-efficient for complex logic, but needs a secure sandbox and is harder to constrain.

**34. How do agents handle images, audio and other non-text media?**
Use multimodal models for perception (screenshots, documents, images); convert media to the form each step needs (captions, OCR, transcripts); store large media by reference rather than in context; add tools that produce media (image generation, TTS, charts); and manage the large token cost of images with resizing and selective inclusion.

**35. How do you manage state in complex agent workflows?**
Explicit typed state objects (task, plan, intermediate results, flags) rather than only chat history; a durable store (database or checkpointer) so runs survive crashes and can pause for humans; idempotent steps; versioned state schemas; and keeping only what's needed in the prompt while the rest stays in external state.

**36. How would you build a support agent that knows when to escalate to a human?**
Route by intent: FAQs → RAG workflow; account actions → agent with scoped tools; policy is enforced in tool code. Escalate to a human on explicit request, low confidence, repeated failure, policy edge cases, high-value or sensitive actions, or negative sentiment, passing a summary and context so the customer doesn't repeat themselves. Measure resolution rate, escalation precision, policy violations and CSAT. (→ 15.4)

**37. What is agent orchestration, and what tools implement it?**
Coordinating several LLM calls, tools and agents into a workflow: sequencing, routing, parallel fan-out and fan-in, state passing, error handling and human approvals. Implement with plain code for simple flows, or graph frameworks (LangGraph), durable workflow engines (Temporal) or agent SDKs for complex, long-running ones.

**38. What is Sakana Fugu, and how does it coordinate several models?**
Per the Outcome School summary of Sakana's report: Fugu is a family of "orchestrator" models that don't answer on their own but route work to a pool of frontier models. The fast variant scores worker models from the question's hidden state with a small selection head and sends the question to the best one. Fugu-Ultra writes a workflow per question (subtasks, which model handles each, what earlier results each can see, which model aggregates), supporting chains, best-of-N and tree-style collaboration; it's trained with SFT, evolutionary strategies and RL (GRPO). Verify benchmark claims in the original report.

**39. How do you let an agent run code safely?**
Run code in isolated containers or microVMs (gVisor, Firecracker, E2B-style sandboxes) with no host access; restrict network egress (allow-list or none); CPU, memory, time and disk limits; read-only mounts and scoped credentials; fresh environments per session; output size limits; and logging. Never execute model-written code in the application process.

**40. Scenario: an agent repeats the same steps forever. How do you detect and break the loop?**
Detect repeated identical tool calls or states (hash recent actions), lack of progress over N steps, and step/time/cost limits. Break by injecting a message telling the model it's repeating and to change approach, forcing a re-plan, switching strategy or model, or escalating to a human. Fix root causes: unclear stop criteria, unhelpful tool errors, or missing tools.

**41. Scenario: two tools give the agent contradictory answers. How should it decide?**
Give sources priority and freshness metadata (system of record beats cache); instruct the agent to surface conflicts rather than pick silently; query an authoritative tool to break the tie; have it reason about which is more reliable and cite both; and escalate to a human when the decision matters.

**42. Scenario: each task burns far too many tokens. How do you cut usage?**
Read traces to see where tokens go. Then: trim tool outputs (filters, pagination, summaries); clear or compact old context; reduce the number and verbosity of tool definitions or load them on demand; prompt caching; smaller models for subtasks; better tools so fewer steps are needed; and caching repeated tool calls.

**43. Scenario: tasks keep blowing past their cost budget. How do you enforce limits?**
Hard limits in the harness: track tokens, cost, tool calls and wall time per task, and stop or downgrade when thresholds are hit. Tell the agent its remaining budget so it can plan; warn at 80%; switch to cheaper models when nearing the cap; require approval to extend; and alert on outliers.

**44. Scenario: the agent assumes tools can do things they can't. How do you fix it?**
Improve tool descriptions (what it can't do, examples), tighten schemas with enums and formats, validate arguments and return clear errors, reduce overlapping tools, add few-shot examples of correct usage, and evaluate tool-call accuracy on a test set.

**45. Scenario: an agent wiped a production database. How do you make sure it never happens again?**
Least privilege: agents get read-only or scoped credentials; no production write access by default. Destructive operations require human approval; use dry-runs, soft deletes and staging environments; deny-list dangerous commands; keep backups and point-in-time recovery; and log everything. Then run a blameless post-mortem on how the permissions allowed it.

**46. Scenario: with dozens of tools, the agent often picks the wrong one. What do you do?**
Consolidate overlapping tools; rename and rewrite descriptions to make boundaries obvious; retrieve a relevant subset of tools per query (tool search) instead of listing all; route by intent to specialized subagents with smaller toolsets; add examples; and measure selection accuracy with evals.

**47. Scenario: tasks take too long to finish. How do you speed the agent up?**
Profile the trace. Run independent tool calls in parallel; use faster models for simple steps; cut unnecessary reasoning or verification loops; cache tool results; improve tools so tasks need fewer steps; precompute or prefetch context; stream progress to the user; and use subagents for parallel exploration.

**48. Scenario: after hours of work, an agent confidently drifts off-task. How do you diagnose and fix it?**
Inspect traces around compaction points and goal restatements; drift often follows lossy summaries or accumulated noise. Fix by keeping the goal and acceptance criteria pinned in a persistent task file or the system prompt; structured progress notes; periodic checkpoints that compare work against the goal (verifier or human); re-planning at milestones; and splitting work into bounded subtasks with clear done criteria.

**49. Scenario: the right tool is chosen but with the wrong arguments. How do you fix parameter extraction?**
Clarify parameter descriptions with formats and examples; use enums and strict typing; normalize inputs in code (dates, IDs); add a validation step that echoes back errors; resolve ambiguous references with a lookup tool first; ask the user when values are missing instead of guessing; and include tricky cases in the eval set.

**50. How do computer-use agents operate a desktop?**
A loop: take a screenshot → the vision-capable model decides an action (click coordinates, type text, key press, scroll) → the harness executes it on a real or virtual desktop → new screenshot → repeat. Challenges: precise grounding of clicks, latency per step, long horizons, and safety (they can act on anything visible). Run in VMs with limited permissions and confirmations for sensitive steps.

**51. How do browser agents navigate websites?**
Like computer use but scoped to a browser, usually via automation (Playwright, Chrome DevTools Protocol). The agent observes the page through the DOM or accessibility tree (often more reliable than pixels) plus screenshots, chooses actions (navigate, click element, fill form), and loops. Risks: prompt injection from web pages, sign-ins and payments, CAPTCHAs, and brittle sites.

**52. What does LangChain provide?**
A framework of composable abstractions for LLM apps: chat model wrappers across providers, prompt templates, output parsers, document loaders, text splitters, embeddings and vector store integrations, retrievers, tools, and agents. Components compose into chains (LCEL pipelines). Useful for fast prototyping and integrations; critics cite abstraction overhead, so many production teams use it selectively.

**53. What does LangGraph add for agent workflows?**
A library for building stateful agent workflows as graphs: you define a typed state, nodes (functions that read and update state), and edges (including conditional routing and cycles). It provides checkpointing (persistence and resume), interrupts for human-in-the-loop, streaming and multi-agent patterns. It gives explicit control over the loop, unlike opaque agent executors.

**54. What is the Open Knowledge Format (OKF)?**
An open standard published by Google Cloud's Data Cloud team (v0.1, June 2026) for recording what an organization knows about its data and systems as a folder of plain Markdown files with YAML frontmatter (the only required field is `type`). It records the *meaning* of data (definitions, caveats, relationships), not the data itself, so any agent or tool can read one common format instead of guessing what tables and fields mean.

## 20.8 Vision, Speech and Multimodal


**1. How do multimodal models handle different kinds of input?**
Models that understand or generate several modalities (text, images, audio, video). Each modality is turned into embeddings by a modality-specific encoder (ViT for images, audio encoders for speech), projected into a shared space or the LLM's token space, and processed jointly by a transformer. Native multimodal models tokenize all modalities and train jointly from the start. (→ 14.2)

**2. How does a vision-language model see an image?**
The image is resized and split into patches; a vision encoder (ViT, often CLIP/SigLIP-pretrained) produces patch embeddings; a projector (MLP or a resampler like Q-Former/Perceiver) maps them into the LLM's embedding space as "image tokens"; the LLM attends to them alongside text. High-resolution images are tiled into crops, which multiplies token count.

**3. What is an image embedding?**
An image encoder (CNN or ViT) maps an image to a vector capturing its semantic content. With contrastive training on image–text pairs (CLIP), the vectors align with text embeddings so similar concepts are close across modalities. Used for image search, deduplication, classification and as VLM inputs.

**4. How was CLIP trained, and why is it everywhere?**
CLIP trains an image encoder and a text encoder jointly on ~400M image–caption pairs with a contrastive loss: in each batch, matching pairs should have high cosine similarity and mismatched pairs low. Result: a shared embedding space enabling zero-shot classification (compare an image with text prompts like "a photo of a dog"), text–image search, and vision encoders and text conditioning for VLMs and diffusion models.

**5. What are the main architecture patterns for multimodal models?**
(1) Dual encoders with contrastive alignment (CLIP, SigLIP) for retrieval. (2) Encoder + projector + LLM (LLaVA-style) for understanding. (3) Cross-attention fusion (Flamingo: LLM layers cross-attend to visual features). (4) Query-based resamplers (BLIP-2 Q-Former). (5) Native early-fusion models that tokenize all modalities into one transformer (Chameleon, GPT-4o-style). (6) Diffusion models conditioned on text for generation.

**6. How do diffusion models generate images?**
Training: add Gaussian noise to images over many steps and train a network to predict the noise (or velocity) at each step, conditioned on text embeddings. Generation: start from pure noise and iteratively denoise into an image. Latent diffusion (Stable Diffusion) works in a compressed VAE latent space for efficiency; classifier-free guidance strengthens prompt adherence; newer models (SD3, Flux) use diffusion transformers and flow matching (rectified flow).

**7. How do modern text-to-speech systems work?**
Converting text to natural speech. Older pipelines: text → acoustic model (Tacotron, FastSpeech) → mel spectrogram → vocoder (WaveNet, HiFi-GAN). Modern: end-to-end models (VITS), and LLM-style models that generate neural audio codec tokens (VALL-E, many commercial TTS systems) with zero-shot voice cloning from short samples, plus streaming TTS for low-latency agents.

**8. How does Whisper transcribe speech?**
Whisper is an encoder–decoder transformer. Audio is resampled to 16 kHz, converted to 30-second log-mel spectrogram windows, encoded, and the decoder autoregressively generates text tokens, with special tokens for language, task (transcribe or translate) and timestamps. Trained on ~680k hours of weakly supervised multilingual data, which makes it robust to accents and noise.

**9. Break down the latency budget of a real-time voice agent.**
Target ~500–1000 ms from user stops speaking to first audio. Typical budget: end-of-turn detection 200–500 ms (VAD silence threshold or semantic turn detection; often the largest), streaming ASR finalization 100–300 ms, LLM time to first token 200–500 ms, TTS time to first audio 100–300 ms, network and audio buffering 50–200 ms. Biggest levers: smarter turn detection, faster LLM TTFT (smaller model, prompt caching, co-location), streaming everything, and starting TTS on the first sentence.

**10. How does a voice agent know the user has finished talking?**
Deciding when the user has finished their turn so the agent can respond, without cutting them off or waiting too long. Methods: VAD with a silence threshold (simple, but pauses cause interruptions), semantic end-of-turn models that look at the transcript ("I want to book a flight to…" is incomplete), prosody cues, and combinations with adaptive thresholds.

**11. Why does sending text to TTS sentence by sentence reduce latency?**
Instead of waiting for the full LLM response, the system splits the streaming text at sentence (or clause) boundaries and sends each chunk to TTS as soon as it completes. The user hears the first sentence while the rest is still being generated, cutting time-to-first-audio to roughly LLM TTFT plus first-sentence generation plus TTS startup.

**12. What is speculative (pre-emptive) generation in a voice agent?**
Starting LLM generation on the partial or interim transcript before the user is confirmed finished. If the final transcript matches (or nearly matches), the response is ready immediately; if the user keeps talking, the speculative output is discarded. It trades extra compute for lower perceived latency.

**13. How do filler phrases hide tool latency?**
Short utterances spoken while a slow operation runs ("Let me check that for you…", "One moment while I look up your order"). They keep the conversation natural during tool calls, telling the user the agent is working instead of leaving dead air.

**14. How should a voice agent handle a tool call that takes a long time?**
Speak a filler or progress message immediately; run the tool asynchronously; set timeouts with fallback responses; give periodic updates if it runs long; keep listening so the user can interrupt or add info; for very long tasks, offer a callback or follow-up message; and optimize or prefetch likely tool calls.

**15. How does a voice agent's system prompt differ from a text chatbot's?**
Output is heard, not read: short sentences, no Markdown, bullets, tables, URLs or emojis; spell out numbers, dates and abbreviations as spoken; one question at a time; confirm critical details by reading them back; conversational tone; handle interruptions and unclear ASR gracefully ("Sorry, did you say fifteen or fifty?"); and keep responses brief to reduce latency and listener fatigue.

**16. How does tool calling work inside a voice conversation?**
Same as text: the LLM receives tool schemas and emits structured calls; the harness executes them and returns results. Voice-specific: play filler speech during execution, keep tool calls fast or async, confirm actions verbally before irreversible steps, and convert results into speakable responses. Realtime speech APIs support tool calls within the audio session.

**17. How do you capture dates, phone numbers and addresses accurately by voice?**
Ask for one item at a time; use ASR hints and constrained grammars for digits and formats; normalize with code (date parsers, phone validation, address verification APIs); read values back for confirmation ("That's 5-5-5, 0-1-2-3, correct?"); allow DTMF keypad entry for numbers on phone calls; and re-prompt on validation failure.

**18. What is SSML, and what can you control with it?**
Speech Synthesis Markup Language: XML tags that control TTS output, such as `<break time="300ms"/>` for pauses, `<say-as interpret-as="telephone">` or "date" for formatting, `<phoneme>` for pronunciation, `<prosody rate pitch volume>` for delivery, and `<emphasis>`. Generate it from LLM output (or have the LLM emit it) where the TTS engine supports it.

**19. How do you get TTS to say names, brands and acronyms correctly?**
Pronunciation dictionaries or lexicons (word → phonemes); SSML `<phoneme>` tags (IPA) or `<sub alias="...">`; text normalization before TTS (spell acronyms with spaces, "S Q L" vs "sequel"); respelling hints; and testing a list of critical terms with the chosen voice.

**20. How do you improve speech recognition on domain vocabulary?**
Keyword boosting or phrase hints (custom vocabulary) supported by most ASR APIs; contextual biasing with the expected entity list for the conversation (e.g. the customer's medications); fine-tuning the ASR model on domain audio; post-processing with fuzzy matching against known entity lists; and LLM-based transcript correction using context.

**21. How do you make a voice agent robust to accents and noise?**
Choose ASR models trained on diverse accents and evaluate word error rate per accent; noise suppression and echo cancellation on the client; robust VAD; fine-tuning on representative audio; confirmation strategies for low-confidence transcripts; letting the LLM tolerate ASR errors; and fallback to DTMF or human handoff.

**22. How do you handle callers who switch languages mid-call?**
Use multilingual ASR with automatic language identification per utterance (or code-switching-capable models); pass the detected language to the LLM and instruct it to respond in the user's current language; use a multilingual TTS voice or switch voices; and test code-switched speech explicitly.

**23. How can a voice agent detect emotion and adjust its tone?**
Combine acoustic emotion recognition (pitch, energy, speaking rate) with text sentiment on the transcript; pass emotion signals to the LLM to adapt wording (apologize, slow down, simplify); use expressive TTS with style or emotion control (or SSML prosody); and escalate to humans on sustained frustration.

**24. How should a voice agent cope with transcription errors?**
Use ASR confidence scores: confirm or re-ask for low-confidence critical values; let the LLM infer intent from noisy transcripts with context; constrain expected answers where possible; give n-best hypotheses to the LLM; design graceful clarification prompts; and track word error rate and misunderstanding rate by intent.

**25. How do you support barge-in, where the user interrupts the agent?**
Keep listening while speaking (with echo cancellation so the agent doesn't hear itself); when VAD detects real user speech, stop TTS playback immediately, cancel or pause LLM generation and pending audio, record how much of the response was actually spoken (so context reflects what the user heard), and process the new utterance. Tune to ignore backchannels ("uh-huh") and noise.

**26. Cascaded ASR → LLM → TTS vs native speech-to-speech: what are the trade-offs?**
*Cascaded*: modular (best-in-class components, any LLM), transparent transcripts for logging and guardrails, easier tool calling and control; but higher latency and loses paralinguistic information (tone, emotion). *Native speech-to-speech*: lower latency, natural prosody, understands and produces emotion and interruptions more naturally; but less control, harder to debug and guard, fewer model choices, and often costlier.

**27. Half-duplex vs full-duplex voice agents: what's the difference?**
Half-duplex: one party speaks at a time, like a walkie-talkie; the agent doesn't listen while talking (or handles interruptions crudely). Full-duplex: the agent listens and speaks simultaneously, enabling natural interruptions, backchannels and overlapping speech, like human conversation. Full-duplex is harder (echo cancellation, deciding when to yield).

**28. WebRTC or WebSocket for a voice agent, and why?**
WebRTC for real-time audio from browsers and mobile: UDP-based with jitter buffers, packet-loss concealment, built-in echo cancellation, noise suppression, and NAT traversal, giving lower latency on poor networks. WebSocket (TCP) is simpler for server-to-server streaming or prototypes, but head-of-line blocking adds latency under packet loss. Common setup: WebRTC from client to media server, WebSockets between backend services.

**29. What do SIP and RTP each do?**
SIP (Session Initiation Protocol) is signaling: it sets up, modifies and ends calls (who's calling whom, codecs). RTP (Real-time Transport Protocol) carries the actual audio/video media packets once the session exists. Voice agents on phone networks connect via SIP trunks and receive audio over RTP.

**30. Why is speech recognition worse on phone calls, and how do you compensate?**
Telephony audio is narrowband (8 kHz sampling, ~300–3400 Hz), compressed with lossy codecs (G.711, G.729), with packet loss, background noise and varied handsets. Improve with ASR models trained on telephony audio (8 kHz models), fine-tuning on call recordings, noise suppression, keyword boosting, and confirmation strategies for critical values.

**31. How does an outbound calling system tell voicemail from a live person?**
Answering machine detection (AMD): analyze the first seconds of audio, e.g. a short "Hello?" followed by silence suggests a human; a long continuous greeting suggests voicemail; detect the beep tone. Modern approaches use ML classifiers on audio and transcript ("leave a message after the tone"). Then branch: leave a voicemail message after the beep, or start the conversation.

**32. Which metrics would you track for a voice agent?**
Latency (time to first audio, end-to-end response time), ASR word error rate (by accent and noise level), turn-taking quality (interruption rate, false barge-ins), task success and containment rate, transfer-to-human rate, call duration, CSAT, TTS naturalness (MOS ratings), and compliance (required disclosures). Use simulated callers (TTS-driven test agents) for regression testing.

**33. How does multimodal RAG differ from text RAG?**
Retrieval over images, tables, charts, audio or video, not just text. Differences: indexing uses multimodal embeddings, captions, OCR or page-image embeddings (ColPali); retrieved items may be images that need a VLM to interpret at generation time; chunking means regions, pages or video segments; and evaluation must check visual understanding.

**34. How would you build a system that understands both images and text?**
Choose an approach: a VLM that takes both directly (simplest), or a pipeline that converts images to text first (OCR, captioning) then uses an LLM. Handle image preprocessing (resizing, tiling), token cost, storage by reference, multimodal embeddings for search, and evaluation on mixed inputs.

**35. How do shared embedding spaces enable cross-modal search?**
Embeddings from encoders trained to map different modalities into one shared space (CLIP-style contrastive training). Cross-modal search embeds a query in one modality (text) and finds nearest neighbors among items in another (images, video frames, audio) because semantically matching items are close.

**36. How do you evaluate multimodal systems?**
Task benchmarks (VQA, document QA such as DocVQA, chart QA, MMMU, captioning metrics), cross-modal retrieval recall@k, hallucination checks for visual grounding (objects described that aren't present, e.g. POPE), human evaluation of descriptions, robustness to image quality, safety tests including cross-modal attacks, and latency and cost per input.

**37. What makes real-time multimodal processing hard?**
High data rates (video frames, audio streams), latency budgets, large token counts per image or frame, synchronizing modalities, GPU cost, network bandwidth, deciding which frames to process (sampling, change detection), and handling interruptions and streaming outputs.

**38. How do AI systems understand video?**
Sample frames (fixed rate, scene-change detection, or keyframes); encode frames with vision encoders (with token compression across time); add the audio transcript; feed to a video-capable model or index segments for retrieval; and use temporal grounding (timestamps) in answers. For long videos, hierarchical summarization or retrieval over segments.

**39. What is visual question answering?**
Answering natural-language questions about an image ("How many people are wearing hats?"). It requires combining visual perception with language understanding and reasoning. Modern VLMs handle it in general form; benchmarks include VQAv2, GQA, TextVQA, and document variants like DocVQA.

**40. How do models understand documents where layout carries meaning?**
Extracting structure and meaning from documents (forms, invoices, PDFs, tables) where layout carries meaning. Approaches: OCR + layout-aware models that combine text, position and visual features (LayoutLM family); OCR-free models reading page images directly (Donut, Nougat); and modern VLMs that read rendered pages, plus specialized table-structure models.

**41. How do you fine-tune a vision-language model?**
Collect image–instruction–answer data for your task; usually freeze the vision encoder and fine-tune the projector and LLM with LoRA (or unfreeze the encoder for domain-shifted images such as medical or satellite); match the model's image preprocessing and chat template; mask loss to answers; evaluate on held-out task data and check for regression on general abilities.

**42. What drives latency and cost in multimodal production systems?**
Images and video consume many tokens (hundreds to thousands per image, more for high resolution); video multiplies by frames; audio adds ASR and TTS cost. Reduce by resizing and cropping to what matters, choosing lower-detail modes, sampling fewer frames, caching embeddings and captions, pre-processing with cheaper specialized models (OCR, detectors), and routing simple text-only requests away from VLMs.

**43. How do you moderate content that mixes images, audio and text?**
Run classifiers per modality (image nudity and violence models, audio transcription + text moderation, OCR on images for embedded text), plus multimodal classifiers or VLM judges for combinations (harmless image + text that together are harmful, memes), hash matching for known illegal content, and human review for edge cases.

**44. How do current text-to-video models work?**
Generating video clips from text (and optionally images). SOTA systems (Sora, Veo, Kling, Runway, open models such as HunyuanVideo and Wan) use diffusion transformers over spatio-temporal latent patches from a video VAE, trained with diffusion or flow matching on large captioned video datasets, often with re-captioning for better text alignment. Challenges: temporal consistency, physics, long durations, compute cost, and misuse.

**45. Early fusion vs late fusion: what's the difference?**
*Early fusion*: combine modalities at the input or low-level feature stage (concatenate tokens into one transformer); enables rich cross-modal interactions but costs more compute and needs aligned training data. *Late fusion*: process each modality separately and combine at the decision level (average scores, concatenate final embeddings); simpler and modular but misses fine-grained interactions. Intermediate fusion (cross-attention between modality streams) sits between.

**46. Scenario: the vision-language model describes things that aren't in the image. How do you fix it?**
Measure object hallucination rates on a labeled set. Then: higher-resolution input or tiling for small details; prompts that ask it to describe only what's visible and say "unclear"; grounding with detectors or OCR outputs in the prompt; a stronger model; fine-tuning on accurate, grounded captions (and negatives); and verification passes for critical claims.

**47. Scenario: a VLM handles single images well but fails on long multi-page documents. What do you change?**
Retrieve the relevant pages first (page-level retrieval with ColPali or OCR text search) instead of sending everything; process pages individually and aggregate (map-reduce); include page numbers and structure; use models with longer multimodal context; convert pages to text with layout-aware parsing for text-heavy content; and evaluate on multi-page QA.

**48. Scenario: a multimodal model answers from the text and ignores the image. How do you fix it?**
Check the image is actually passed correctly (preprocessing, format, token placement). Then: prompt to ground answers in the image; avoid text that suggests an answer; fine-tune with data where the answer requires the image (and counterfactual pairs where text priors mislead); evaluate with tests where text-only answers fail; or use a model with stronger visual grounding.

**49. Scenario: the image model ignores precise layout or control instructions. How do you get more control?**
Use stronger text encoders (T5-based or LLM-based) and models known for prompt adherence; add structural control (ControlNet with edges, depth or pose; IP-Adapter for reference images; regional prompting; layout-to-image); tune classifier-free guidance scale; use prompt rewriting; inpainting for local edits; and fine-tune with LoRA/DreamBooth for specific subjects or styles.

**50. Scenario: generated images are sharp but all look alike. How do you restore diversity?**
Lower the classifier-free guidance scale (high guidance increases fidelity but reduces diversity); vary seeds and prompts (prompt augmentation); use different samplers or add stochasticity; check for overfitting or mode collapse from fine-tuning on small datasets (more varied data, regularization images); and measure diversity metrics (e.g. pairwise distances) alongside quality metrics (FID, human ratings).

**51. Scenario: image generation is too slow. How do you speed up sampling?**
Faster samplers (DPM-Solver++, fewer steps); distilled few-step models (LCM, SDXL Turbo, consistency models, rectified-flow distillation); lower resolution then upscale; FP16/FP8 and compiled kernels (TensorRT, torch.compile); caching of intermediate features across steps (DeepCache-style); batching requests; and smaller model variants.

## 20.9 Measuring Quality


**1. How do you evaluate an AI agent?**
Measuring whether agents complete tasks reliably, safely and efficiently: task success in realistic sandboxed environments, trajectory quality (tool choice, ordering, wasted steps), policy compliance, cost and latency, and consistency across repeated trials (pass^k). Uses automated graders, LLM judges on transcripts, simulated users, and human review. (→ 10.9)

**2. What does evaluating an LLM involve?**
Assessing model or application outputs against a definition of quality: benchmarks for general capability, task-specific test sets with reference answers or rubrics, deterministic checks, LLM-as-judge, human evaluation, and online product metrics. For applications, eval sets built from real usage matter more than public benchmarks. (→ Part 11)

**3. What does observability mean for agents?**
Tracing what agents do in production: every model call, tool call, intermediate reasoning and state change, with tokens, cost, latency, errors and outcomes, so you can replay failed runs, spot loops or drift, measure cost per task, and turn failures into eval cases.

**4. What is evaluation-driven development?**
Building the eval set and metrics first (like TDD for AI), then iterating on prompts, retrieval, models and tools against it. Each change is accepted only if evals improve without regressions. Error analysis drives what to build next, and production failures are continuously added to the eval set.

**5. Why does a clear definition of done limit how good an AI system can be?**
Models optimize for whatever we measure or specify. If success is vague, outputs that look plausible pass and real failures slip through; agents also need a checkable finish line to know when to stop. Clear, testable acceptance criteria (rubrics, tests, verifiers) determine what quality you can achieve and measure.

**6. Which metrics do you use to judge LLM outputs?**
Depends on the task: exact match, F1 or accuracy for closed answers; pass@k and unit tests for code; schema validity and field accuracy for extraction; faithfulness, relevance and correctness for RAG (often judge-scored); rubric scores or pairwise win rate for open-ended generation; plus safety, latency and cost. Validate any LLM judge against human labels.

**7. What do BLEU, ROUGE and BERTScore measure, and when are they useful?**
*BLEU*: n-gram precision against references with a brevity penalty; classic for machine translation. *ROUGE*: n-gram and longest-common-subsequence recall; classic for summarization. *BERTScore*: similarity of contextual token embeddings, which captures paraphrase better. All need references and correlate weakly with quality for open-ended LLM outputs; use them for regression tracking on constrained tasks, not as the main quality metric for chat.

**8. How does G-Eval use an LLM as an evaluator?**
An LLM-as-judge framework: give a strong model the task, evaluation criteria and auto-generated evaluation steps (chain of thought), ask for a score on a defined scale, and weight scores by the token probabilities of each score value to get finer-grained results. It correlated better with human judgments than BLEU/ROUGE on summarization and dialogue.

**9. What are the weaknesses of LLM-as-a-judge, and how do you counter them?**
Using a strong model to grade outputs with rubrics or pairwise comparisons. Scales cheaply. Limitations: position bias, verbosity bias, self-preference, sensitivity to prompt wording, weak judgment in specialized domains, inconsistency across runs, and cost. Mitigate with clear rubrics, swapped orderings, binary or pairwise judgments, reasoning before verdicts, and regular validation against human labels. (→ 11.3)

**10. How do you run a sound human evaluation?**
Define clear rubrics with examples; recruit raters with the right expertise; blind them to which system produced each output; randomize order; use pairwise comparisons for subtle differences; collect several ratings per item; measure inter-rater agreement; calibrate raters with gold examples; and size the sample for statistical power.

**11. How do you red-team an LLM application?**
Adversarially probing a system to find harmful, insecure or policy-violating behavior before attackers or users do. Process: define threat model and harm categories; combine domain experts, security testers and diverse perspectives; use manual attacks plus automated generation of adversarial prompts (jailbreaks, injections, data extraction, tool misuse); log findings by severity; fix; and re-test. Turn findings into regression tests.

**12. How do you measure hallucination?**
For grounded tasks: extract claims and verify each against the source (NLI models or LLM judges) to compute a faithfulness rate. For open-domain facts: compare with references or retrieved evidence, self-consistency across samples (SelfCheckGPT), and uncertainty signals (token log-probabilities). Report hallucination rate on a labeled eval set by category. (→ 11.6)

**13. What is adversarial testing?**
Testing with deliberately difficult or malicious inputs: prompt injections, jailbreaks, perturbations (typos, paraphrases, formatting), out-of-distribution inputs, edge cases, and attempts to extract data or misuse tools. Measures robustness and safety rather than average-case quality.

**14. How do you build regression tests for an AI app?**
Collect representative and critical cases (core use cases, past bugs, edge cases, safety cases) with expected behaviors; use deterministic assertions where possible (format, required facts, banned content) plus LLM-judge checks with thresholds; run on every change in CI; track pass rates over time; and add every production failure as a new test.

**15. What do MMLU, HumanEval and GSM8K test, and how much should you trust them?**
MMLU: multiple-choice knowledge across 57 subjects. HumanEval: Python function synthesis graded by unit tests (pass@k). GSM8K: grade-school math word problems. They give comparable general-capability signals but saturate, may be contaminated, are sensitive to prompting format, and don't predict performance on your specific task. Use them for shortlisting, then evaluate on your own data.

**16. What is benchmark contamination, and how do you detect it?**
Test questions (or close variants) appearing in training data, inflating scores. Guard with n-gram overlap checks against training corpora, held-out private test sets, newly created or time-split questions (after the training cutoff), perturbed or rephrased versions to see if scores drop, and canary strings in published benchmarks.

**17. Scenario: the new model beats the old one on every benchmark, yet users say it's worse. Why, and what do you do?**
Benchmarks don't reflect your users' tasks: they may be contaminated or saturated, and the model may have changed in ways benchmarks miss (verbosity, tone, refusals, formatting, instruction-following on your prompts, latency). Prompts tuned for the old model may also not transfer. Find it by sampling real complaints, running side-by-side comparisons on production traffic, slicing your own evals by category, and doing error analysis; then re-tune prompts or roll back.

**18. How do you evaluate a RAG system end to end?**
Labeled set of real questions with reference answers and relevant documents (including unanswerable and multi-hop cases). Measure retrieval (recall@k, MRR, nDCG), generation (faithfulness, answer relevance, correctness, citation accuracy) and end-to-end metrics (latency, cost), then online signals (thumbs, follow-ups, escalations). (→ 9.7)

**19. How do you measure agent quality?**
Task success rate on realistic tasks in sandboxed environments, measured over multiple trials; trajectory metrics (tool accuracy, unnecessary steps, policy violations); efficiency (tokens, cost, time); robustness to perturbations; safety (attempted harmful actions); and human review of samples. Benchmarks like SWE-bench, τ-bench, WebArena and OSWorld give external reference points.

**20. How would you evaluate a coding agent, and why can SWE-bench scores mislead?**
Evaluate on your own repositories' tasks: hidden tests passing, code review acceptance, regressions introduced, cost and time per task, and human-rated maintainability. SWE-bench can mislead because: tasks come from a small set of popular Python repos likely seen in training (contamination); some tests are weak, so incorrect patches pass; issue descriptions sometimes leak the fix; scaffolding differences and many retries inflate scores; and it doesn't measure code quality, communication or work in your stack. SWE-bench Verified fixed some issues but not all.

**21. Offline vs online evaluation: what is each good for?**
Offline: run the system on fixed datasets before deployment, reproducibly, with labeled references or judges, for fast iteration and regression gating. Online: measure real usage in production (A/B tests, user feedback, task completion, retention, sampled judge scores) to capture real distribution and value. You need both: offline for safety and speed, online for truth.

**22. How do you check outputs for factual consistency?**
Claim decomposition plus verification against source documents (NLI entailment models like AlignScore, QA-based methods like QAGS, or LLM judges), computing the share of supported claims. Also check internal consistency across samples and contradiction with known facts.

**23. How do you evaluate multi-turn conversations?**
Evaluate whole conversations, not single turns: context retention, coherence, consistency, goal completion, handling of topic switches and corrections, and tone. Use scripted or simulated users (LLM personas with goals) to generate conversations at scale, conversation-level rubrics for judges, and human review of samples.

**24. What is a golden dataset, and how do you maintain one?**
Curated, high-quality examples with verified expected outputs that represent core use cases and known edge cases. They serve as the stable benchmark for regression testing, comparing models and prompts, and validating LLM judges. Version them, keep them out of training data, and refresh them as the product evolves.

**25. How do you build an eval set without labels and with little expert time?**
Start from real (or realistic) inputs; use an LLM to draft reference answers or rubrics, then have experts review a subset rather than write from scratch; focus expert time on disagreements and high-risk cases; use pairwise preferences (cheaper than absolute labels); write criteria-based checks instead of full reference answers; and grow the set over time from production failures.

**26. How do you evaluate continuously in production?**
Sample production traffic regularly, run automated judges and checks on it, track scores on dashboards with alerts for drops, add user feedback signals, review flagged cases with humans, add failures to the regression set, and re-run the offline suite whenever models, prompts or data change.

**27. How do you test outputs for bias?**
Define harms and groups relevant to the use case; build test sets with counterfactual pairs (same input, different demographic attribute) and measure output differences; use bias benchmarks (BBQ, WinoBias) for general signals; measure outcome disparities in decision systems (selection rates, error rates per group); include intersectional groups; and review qualitatively for stereotypes.

**28. How do you compare two models or prompts with statistical rigor?**
Use the same test items (paired design); multiple samples per item if outputs are stochastic; paired tests (McNemar for binary outcomes, paired bootstrap or Wilcoxon for scores); confidence intervals on the difference; enough items for the expected effect size; correct for multiple comparisons; and report effect size, not just p-values. (→ 11.5)

**29. How do you test robustness to input variations?**
Generate perturbations of test inputs (paraphrases, typos, formatting changes, different languages, reordered context, irrelevant additions, adversarial prompts) and measure how much outputs and scores change. Report consistency rates and worst-case performance, not just averages.

**30. How does evaluating LLM apps differ from evaluating classic ML models?**
Traditional ML: single correct labels, numeric metrics (accuracy, AUC, RMSE), fixed test sets, deterministic outputs. LLM apps: open-ended outputs with many valid answers, need for rubrics and judges, non-determinism, multi-step pipelines to evaluate at each stage, safety and tone dimensions, prompt sensitivity, and third-party models that change underneath you.

**31. How would you set up evaluation from scratch for a new LLM product?**
(1) Define success criteria with stakeholders. (2) Collect 50–200 realistic inputs, including edge cases. (3) Run the system and do error analysis by reading outputs. (4) Write evaluators for the top failure modes: code checks first, then LLM judges validated against your own labels. (5) Automate runs in CI with dashboards. (6) Add online monitoring and feedback, and feed failures back into the dataset. (→ 11.4)

**32. Scenario: your model passes one fairness metric and fails another. How do you decide?**
Some fairness metrics are mathematically incompatible when base rates differ (e.g. calibration vs equalized odds). Decide with stakeholders, legal and affected groups which notion of fairness matches the context and harms (e.g. equal error rates for safety-critical decisions); document the trade-off and rationale; and mitigate the most harmful disparity, monitoring both.

**33. Scenario: a model that was fair at launch became biased six months later. How should you monitor?**
Monitor outcome metrics per group on production data over time, with alerts on disparity thresholds; track input distribution drift per group; periodically re-run the fairness test suite; collect feedback and appeals by group; and retrain or recalibrate when drift appears. Also check for feedback loops in how training data is collected.

**34. Scenario: an external auditor can't reproduce your results. How do you make evaluation reproducible?**
Version everything: data snapshots, code, model weights, prompts, configs and random seeds; pin dependencies and model versions; log evaluation runs with inputs, outputs and environment; use deterministic settings where possible; provide containerized evaluation pipelines; and document known sources of non-determinism (GPU kernels, sampling, API model updates).

**35. How would you organize red-teaming for a chatbot before launch?**
Scope harm categories for the product (harmful content, misinformation, privacy leaks, prompt injection, off-brand behavior, regulated advice); assemble internal and external testers including domain experts; run structured attack campaigns plus automated adversarial generation; track findings by severity in a shared system; fix and retest; set launch criteria (no open critical issues); and convert findings into regression tests and monitoring.

**36. How do you red-team a multimodal model when text-only tests miss cross-modal attacks?**
Test attacks that hide instructions or harmful requests in images (text rendered in images, typographic attacks, QR codes, steganographic patterns), audio prompts, and combinations where each modality is harmless alone but harmful together. Test OCR-based injection, adversarial perturbations and image-based jailbreaks; evaluate output modalities too (generated images and audio); and use multimodal safety classifiers on both inputs and outputs.

## 20.10 Safety, Privacy and Governance


**1. Why do LLMs hallucinate, and how do you reduce it?**
Fluent outputs that are false or unsupported by the source: invented facts, citations or API calls. Causes: next-token training rewards plausibility, knowledge gaps, and pressure to answer. Mitigate with RAG and citations, allowing "I don't know", lower temperature for factual tasks, verification steps (claim checking, tools such as search or calculators), self-consistency, fine-tuning on abstention, and UX that encourages verification. (→ 11.6)

**2. Explain direct vs indirect prompt injection.**
Input that hijacks the model's instructions. *Direct*: the user types instructions to override the system prompt ("ignore previous instructions…"). *Indirect*: malicious instructions hidden in content the model processes (web pages, emails, documents, tool results, image text) that activate when an agent reads them, which is especially dangerous for agents with tools and private data. (→ 12.1)

**3. How do you build input and output guardrails?**
Inputs: validation (length, format), PII redaction, injection and jailbreak classifiers, topic and policy filters, rate limits. Outputs: schema validation, moderation classifiers, PII and secret scanning, groundedness checks, policy-compliance checks, and blocking dangerous tool actions. Layer cheap checks before expensive ones, define actions for each violation, and monitor false positive and negative rates. (→ 12.3)

**4. What is AI alignment, and why does it matter?**
Making AI systems pursue the goals and values their developers and users intend: helpful, honest, harmless. It matters because capable systems optimizing slightly wrong objectives cause harm (reward hacking, deception, unsafe actions), and the stakes rise as systems get more capable and autonomous. Techniques include RLHF, Constitutional AI, interpretability, scalable oversight and evaluations. (→ 12.4)

**5. How do you find and reduce bias in an AI system?**
Detect: define affected groups and harms, measure outcome disparities and error rates per group, run counterfactual tests, check training data representation, and include intersectional slices. Mitigate: rebalance or augment data, remove proxies, fairness constraints or reweighting in training, threshold adjustments, prompt and policy changes for LLMs, human review for high-stakes decisions, and ongoing monitoring.

**6. Which privacy rules (GDPR, CCPA) shape AI application design?**
Lawful basis and consent for processing; purpose limitation and data minimization; transparency about AI use; data subject rights (access, deletion, correction, objection, and explanation for automated decisions under GDPR Art. 22); data residency and cross-border transfer rules; retention limits; vendor processing agreements (DPAs) with model providers; security; and DPIAs for high-risk processing. I'm not a lawyer, so involve legal counsel for specifics.

**7. How do you protect personal data in prompts and responses?**
Minimize collection; detect and redact or pseudonymize PII before sending to models (re-insert after if needed); use providers with zero-data-retention terms or self-host; scan outputs for leaked PII; encrypt and restrict logs with retention limits; prevent PII from entering training data or memory without consent; and support deletion requests.

**8. What is explainability, and why do users and regulators want it?**
The ability to give humans understandable reasons for a model's outputs (which features mattered, which sources were used, why a decision was made). It matters for user trust, debugging, regulatory requirements (credit, hiring, healthcare), contesting decisions, and detecting bias. For LLM apps, citations and showing evidence are practical forms of explainability.

**9. Interpretability vs explainability: what's the difference?**
Interpretability is understanding *how the model works internally* (mechanisms, representations), often from inherently transparent models or mechanistic analysis. Explainability is producing *human-understandable reasons for specific outputs*, often post hoc (SHAP, LIME, attention maps, counterfactuals, citations), which may not reflect the true internal mechanism.

**10. What is mechanistic interpretability, and why do labs fund it?**
Reverse-engineering neural networks into understandable components: features (directions in activation space, found with sparse autoencoders) and circuits (how features combine, e.g. induction heads). Labs invest because it could let them verify what models know and intend, detect deception or dangerous capabilities, debug failures, and steer behavior, which are safety needs that behavioral testing alone can't meet.

**11. How do you earn user trust in an AI product?**
Be transparent that it's AI and about its limits; show sources and confidence; make it easy to verify, edit or override outputs; behave consistently; handle errors gracefully and admit uncertainty; protect privacy with clear data policies; provide feedback and correction channels; and start with lower-stakes assistance before automation.

**12. What kinds of adversarial attacks target AI systems, and how do you defend against them?**
Inputs crafted to cause wrong or harmful behavior: adversarial perturbations (imperceptible pixel noise), jailbreaks and prompt injection, adversarial suffixes, data poisoning, model extraction via queries, and membership inference. Defenses: adversarial training, input preprocessing and detection, safety classifiers, rate limiting and anomaly detection on query patterns, least-privilege system design, and red-teaming.

**13. What is data poisoning, and what can it do to a model?**
Injecting malicious or corrupted data into training (or RAG) sources to degrade performance, insert backdoors (a trigger phrase causes specific behavior), or bias outputs. Since web-scale training data is hard to vet, a small fraction of poisoned documents can be enough. Defenses: data provenance, filtering and anomaly detection, deduplication, trusted sources, and backdoor testing.

**14. How do you build safety filters for generated content?**
Moderation classifiers on prompts and outputs by category (hate, harassment, sexual, violence, self-harm, illegal activity), with configurable thresholds; specialized models for images and audio; blocklists and hash matching for known illegal content; policy-prompted LLM judges for nuanced cases; human review queues; and appeals. Tune thresholds per product and audience.

**15. What does responsible AI mean in practice, and which frameworks help?**
Developing and deploying AI that is fair, transparent, accountable, safe, private and beneficial. Frameworks: NIST AI Risk Management Framework, ISO/IEC 42001 (AI management systems), the EU AI Act's requirements, OECD AI Principles, and company frameworks (Microsoft Responsible AI Standard, Google AI Principles, Anthropic's Responsible Scaling Policy for frontier risks).

**16. How do you manage copyright and IP risk with generated content?**
Use models and training data with clear licensing; filter outputs for verbatim reproduction of copyrighted text and code (similarity checks, code license scanners); block requests for copyrighted characters or lyrics where required; give users provenance and attribution where relevant; review vendor indemnification terms; and track evolving law on training data and ownership of AI outputs. Get legal advice for specifics.

**17. What does the EU AI Act require from AI engineers?**
The EU's risk-based AI regulation (in force since August 2024, obligations phasing in through 2026–2027). It bans unacceptable-risk uses (e.g. social scoring); imposes strict requirements on high-risk systems (hiring, credit, education, critical infrastructure, some medical uses): risk management, data governance, documentation, logging, human oversight, accuracy and robustness, conformity assessment; sets transparency duties (disclose chatbots, label deepfakes); and places obligations on general-purpose AI model providers. Engineering impact: documentation, logging, evaluations and human-oversight design become requirements.

**18. How do you build audit trails for AI decisions?**
Log for each decision: timestamp, request ID, user or context, inputs (or hashes when sensitive), model and prompt versions, retrieved sources, outputs, confidence, any human override and the final action. Store immutably (append-only, WORM storage) with access controls, encryption and retention rules, and make logs queryable for audits and incident investigations.

**19. What goes into a model card?**
A standardized document describing a model: intended uses and out-of-scope uses, training data overview, evaluation results (including across demographic groups), limitations, biases, ethical considerations and versioning. It supports informed use, accountability, regulatory compliance, and helps downstream teams avoid misuse.

**20. How do you detect and handle misuse of an AI product?**
Usage policies and terms; abuse detection (classifiers, anomaly detection on usage patterns, rate limits); account-level enforcement (warnings, suspensions); monitoring for coordinated misuse; reporting channels; safety classifiers on inputs and outputs; red-teaming for new abuse vectors; and transparency reports.

**21. What is differential privacy, and how is it applied in training?**
A formal guarantee that a model's output changes very little whether or not any single individual's data is included, controlled by a privacy budget ε. In training, DP-SGD clips each example's gradient to bound its influence and adds calibrated Gaussian noise, tracking cumulative privacy loss. It protects against memorization and membership inference at the cost of accuracy and compute.

**22. How does federated learning protect privacy?**
Training across many devices or organizations without centralizing raw data: each client trains on local data and sends model updates (gradients or weights) to a server that aggregates them (FedAvg). Raw data stays local. Updates can still leak information, so it's combined with secure aggregation and differential privacy. Used for keyboard prediction and cross-hospital models.

**23. What belongs in an AI incident response plan?**
Define incident types and severity levels (harmful outputs, data leaks, security breaches, major quality regressions); detection sources (monitoring, user reports, red team); on-call roles and escalation paths; playbooks with containment options (kill switches, feature flags, model rollback, blocking prompts); communication plans (internal, users, regulators); evidence preservation via logs; blameless post-mortems; and follow-up actions with owners.

**24. What is the NIST AI Risk Management Framework?**
A voluntary US framework (2023) for managing AI risks across the lifecycle, organized into four functions: **Govern** (policies, accountability, culture), **Map** (context, intended use, risks), **Measure** (assess and track risks with metrics and testing), and **Manage** (prioritize and act on risks). It has a companion Generative AI Profile for LLM-specific risks.

**25. Scenario: a health chatbot is giving diagnoses it shouldn't. What guardrails do you add?**
Define scope clearly (general information and triage, not diagnosis); system prompt rules plus an input classifier detecting diagnosis or treatment requests; output classifier checking for diagnostic statements; safe response templates that redirect to clinicians; emergency detection with crisis resources; ground answers in vetted medical sources with citations; clinical expert review of test cases; and logging and monitoring with regulatory review.

**26. Scenario: the model outputs copyrighted text verbatim. How do you stop it?**
Output filters checking n-gram overlap against known copyrighted corpora (and code license databases); decline requests to reproduce full texts, lyrics and the like; deduplicate training data to reduce memorization; tune decoding (avoid extremely low-temperature reproduction of long passages); fine-tune refusal and summarization behavior; and monitor with extraction probes.

**27. Scenario: a resume screener rejects more women for engineering roles. How do you fix it?**
Stop or add human review immediately. Measure selection rates and error rates by gender; find causes (historical hiring data bias, proxies like women's colleges or gaps in employment, gendered language); remove proxies, rebalance or reweight data, apply fairness constraints, and adjust thresholds; validate with counterfactual tests (swap gender signals); involve legal and HR; document; and monitor continuously.

**28. Scenario: bias tests pass for gender and race separately but fail for intersectional groups. What do you do?**
Evaluate on intersectional subgroups explicitly (e.g. Black women) even with smaller samples (use confidence intervals and targeted data collection); collect or augment data for underrepresented intersections; apply subgroup-aware fairness methods (multicalibration, multi-group constraints); set acceptance criteria for intersectional metrics; and monitor them in production.

**29. Scenario: a customer denied a loan asks for an explanation under GDPR. How do you provide one?**
GDPR gives rights around solely automated decisions with legal effects (Art. 22): meaningful information about the logic, and the right to human review and to contest. Provide the main factors behind the decision (feature attributions such as SHAP, reason codes), counterfactual guidance ("approved if income ≥ X or debt ≤ Y"), a human review channel and a correction process. Design for this upfront: interpretable models or reliable explanation methods, logged decision data and documented logic. Check specifics with legal counsel.

**30. Scenario: a user asks to be forgotten, but their data influenced the model weights. How do you respond?**
Delete their data from datasets, RAG indexes, logs and memory immediately (straightforward). For weights: options include retraining without the data at the next scheduled training run (exact but costly; sharded training like SISA makes it cheaper), machine unlearning methods (approximate, hard to verify), and output filters that prevent revealing their data in the meantime. Document the approach and timeline; prefer architectures that keep personal data out of weights (RAG over fine-tuning). Legal interpretation varies, so consult counsel.

**31. Scenario: your system may be high-risk under the EU AI Act. How do you prepare?**
Confirm classification against Annex III use cases with legal counsel. Then implement: a risk management system; data governance (quality, representativeness, bias checks); technical documentation; automatic logging; transparency information for deployers; human oversight design; accuracy, robustness and cybersecurity testing; a quality management system; conformity assessment and CE marking; registration in the EU database; and post-market monitoring and incident reporting.

**32. Scenario: differential privacy cost you too much accuracy. How do you rebalance?**
Tune the privacy budget ε with stakeholders; use larger batches and more data (noise amortizes); pretrain on public data and apply DP only during fine-tuning on private data; use parameter-efficient DP fine-tuning (fewer noised parameters); optimize clipping norms and hyperparameters for DP; or apply DP selectively to the most sensitive data. Report the privacy–utility curve to inform the decision.

**33. Scenario: one participant in federated training sends poisoned updates. How do you defend?**
Robust aggregation (coordinate-wise median, trimmed mean, Krum, norm clipping of updates); anomaly detection on client updates (outlier distance, inconsistent directions); client reputation and authentication; limits on each client's influence; validation on a trusted held-out set before accepting rounds; and differential privacy, which also bounds individual influence.

**34. Scenario: a hiring model relies on features that proxy for protected attributes. How do you remove them?**
Identify proxies by testing how well each feature (or combination) predicts protected attributes; remove or transform strong proxies (zip code, certain schools, names, employment gaps); use fairness-aware training (adversarial debiasing, constraints) and evaluate outcomes by group, since removing features alone doesn't guarantee fairness; audit regularly; and keep humans in final decisions.

**35. Scenario: a model's decisions feed back into its training data and amplify bias. How do you break the loop?**
Example: predictive policing sends patrols to areas flagged high-risk, generating more recorded incidents there, which reinforces the model. Break it with exploration (allocate some decisions independently of the model), correcting for selection bias in training data (only observing outcomes where action was taken), outcome measures not driven by the model's own interventions, fairness monitoring over time, and human oversight of high-impact allocations.

**36. Scenario: your image model is used to make fake news photos. How do you add watermarking and provenance?**
Embed invisible watermarks robust to compression and cropping (e.g. Google's SynthID for images, or training-based watermarks in diffusion models); attach C2PA content credentials (cryptographically signed provenance metadata); offer a public detection API; and combine with policy (block generation of real people or news-style imagery of real events) and moderation. Note watermarks can be degraded by heavy edits, and metadata can be stripped, so use layers.

**37. Scenario: users have no way to contest an AI decision. How do you design appeals?**
Notify users with a clear reason and how to appeal; provide an easy appeal channel; route appeals to trained human reviewers with access to the decision's inputs and explanation; set response-time SLAs; allow users to add new information; track overturn rates to find model problems; and feed confirmed errors back into training and evaluation.

**38. Scenario: an auditor asks about a six-month-old decision and there are no logs. What now, and what do you build?**
Now: be transparent about the gap, reconstruct what you can (model version deployed then, input data from source systems), and document. Going forward: log every decision with inputs, model, prompt and version, outputs, explanations, confidence and human actions in immutable storage with retention matching regulatory needs; version models and data so past decisions can be replayed; and test audit retrieval regularly.

**39. Scenario: anonymized data was re-identified. How do you prevent that?**
Quasi-identifiers (zip code, birth date, gender) can be combined to re-identify people. Use stronger techniques: k-anonymity / l-diversity generalization, aggregation, removing rare combinations, differential privacy for released statistics or synthetic data, strict access controls and data-use agreements instead of public release, and re-identification risk testing before sharing.

**40. Scenario: an open-source model you downloaded might contain a backdoor. How do you check?**
Source models only from trusted publishers and verify checksums/signatures; prefer safetensors over pickle formats (pickle can execute code on load); scan files; evaluate behavior on broad test suites plus trigger-search methods (backdoor detection like Neural Cleanse-style searches, unusual activation patterns); fine-tune and test in isolated environments; and monitor outputs in production. Complete detection isn't guaranteed, so limit what the model can do.

**41. Scenario: you learn an adversary poisoned your training data. How do you respond?**
Treat it as a security incident: contain (roll back to a pre-poisoning checkpoint or restrict the affected model), identify the poisoned data through provenance logs and anomaly analysis, characterize triggered behaviors with targeted testing, remove the data and retrain or fine-tune to unlearn, add filtering and provenance controls to the data pipeline, and communicate to affected users as appropriate.

**42. Scenario: a mental-health chatbot gave harmful advice to someone in crisis. What do you do?**
Immediately: follow your incident plan; reach out to the user if possible with appropriate resources; review and preserve logs; and consider pausing or restricting the feature. Then fix: crisis detection classifiers with high recall that route to vetted crisis responses, hotline resources and human escalation; hard rules against harmful guidance; clinical expert review of policies and test cases; red-teaming with crisis scenarios; monitoring; and a blameless post-mortem. Reassess whether the product scope is appropriate.

**43. Scenario: AI-driven decisions caused real harm. How do you run a blameless post-mortem?**
Focus on systems, not individuals. Build a timeline from logs; identify contributing factors (model error, missing guardrail, data drift, insufficient human review, unclear ownership, UX encouraging over-reliance); ask why each control failed; quantify impact; define corrective actions with owners and deadlines (technical, process, monitoring); share learnings widely; and verify the fixes.

**44. Scenario: radiologists agree with the AI 98% of the time, even when it's wrong. How do you reduce over-reliance?**
That's automation bias. Countermeasures: have clinicians make an independent read before seeing the AI's output; show calibrated uncertainty and highlight low-confidence cases; show evidence (regions, reasoning) rather than just a verdict; periodically insert known cases to audit attention; train users on the AI's failure modes; measure agreement on cases where the AI was wrong; and design workflows where AI is a second reader.

**45. Scenario: moderation flags normal cultural expressions in other markets. How do you adapt it?**
Build market-specific policies with local experts; collect labeled data per language and region; fine-tune or calibrate thresholds per locale; include cultural context in LLM-judge prompts; evaluate false-positive rates per market; route ambiguous cases to local human reviewers; and track appeals by region.

**46. Scenario: your training runs have a large carbon footprint. How do you reduce it?**
Measure first (energy use, carbon intensity per region). Then: train in regions and times with cleaner energy; use efficient hardware and high utilization; smaller or MoE models, better data efficiency and fewer experiments (scaling-law extrapolation, early stopping); reuse pretrained models instead of training from scratch; distill and quantize for efficient inference (inference often dominates lifetime energy); and report emissions.

## 20.11 Running LLMs in Production


**1. How does prompt caching save cost and latency?**
The server stores the KV cache computed for a prompt prefix. When a later request starts with the exact same token prefix (system prompt, tool definitions, documents, earlier turns), it reuses those KV blocks and only prefills the new suffix. This cuts TTFT and cost (providers discount cached input tokens heavily). Requirements: exact prefix match, so put stable content first and variable content last; caches expire after minutes of inactivity. Engines implement it with hashed KV blocks (vLLM) or a radix tree (SGLang).

**2. What are the prefill and decode phases?**
Prefill processes all prompt tokens in parallel to build the KV cache and produce the first token (sets TTFT). Decode generates tokens one at a time, each attending to the cache (sets time per output token). They have different bottlenecks, so serving systems schedule and sometimes deploy them separately. (→ 7.2)

**3. Why is prefill limited by compute but decode by memory bandwidth?**
Prefill multiplies weight matrices by many token vectors at once (matrix–matrix), so each weight byte loaded is reused across hundreds of tokens: high arithmetic intensity, limited by FLOPs. Decode multiplies weights by one token vector per sequence (matrix–vector): every weight and KV byte is read for ~2 FLOPs, far below the GPU's FLOPs-to-bandwidth ratio, so speed is limited by memory bandwidth. Batching raises decode's intensity.

**4. How does chunked prefill protect tail latency?**
Long prompts are split into chunks that are processed across several scheduler iterations alongside ongoing decode steps, instead of one giant prefill that stalls every decoding request. Inter-token latency for active users stays smooth (better p99), and GPU utilization improves by mixing compute-bound and memory-bound work. Trade-off: slightly higher TTFT for the long prompt.

**5. What is prefill/decode disaggregation, and when is it worth it?**
Running prefill and decode on separate GPU pools and transferring the KV cache between them over fast interconnect. Each pool is tuned for its bottleneck (parallelism, batch size, even hardware type), and prefill bursts no longer interfere with decode latency. It pays off at large scale with strict TTFT and ITL SLOs and long prompts; at small scale the KV transfer and complexity aren't worth it.

**6. Walk through the lifecycle of an AI product from idea to production.**
Problem framing (is AI needed? success metrics) → data and feasibility check → prototype with prompting on a strong model → build an eval set → iterate (prompting, RAG, tools, fine-tuning) → safety review and red-teaming → staged rollout (shadow, canary, A/B) → monitoring of quality, cost and drift → feedback loop into evals and data → ongoing model upgrades and cost optimization.

**7. How does LLMOps differ from classic MLOps?**
LLMOps covers operating LLM applications: prompt versioning, eval suites with LLM judges, retrieval pipelines, guardrails, token cost tracking, tracing multi-step chains and agents, provider management and model upgrades. Traditional MLOps centers on training your own models: feature pipelines, training and retraining, model registries, and numeric metrics on labeled data. LLMOps deals more with non-deterministic open-ended outputs, third-party models and per-token costs.

**8. What does it take to serve LLMs in production?**
Either via managed APIs (behind a gateway with retries, fallbacks, caching, logging) or self-hosted with an inference engine (vLLM, SGLang, TensorRT-LLM, TGI) on GPUs: continuous batching, paged KV cache, quantization, tensor parallelism for large models, autoscaling on queue depth, streaming responses, health checks, and observability of TTFT, ITL, throughput and errors. (→ 7.4–7.6)

**9. What is quantization, and why use it?**
Storing weights (and optionally activations and KV cache) in fewer bits, e.g. FP16 → INT8/FP8 → INT4, to cut memory and speed up inference, especially memory-bound decoding. Methods include GPTQ, AWQ, SmoothQuant, FP8 and GGUF k-quants. (→ 7.5)

**10. Post-training quantization vs quantization-aware training: what breaks at 2–4 bits?**
Post-training quantization (PTQ) quantizes a trained model using a small calibration set (GPTQ, AWQ): cheap, works well at 8 bits and usually 4 bits. Quantization-aware training (QAT) simulates quantization during training so the model learns to tolerate it: costly, but best at very low bits. At 2–4 bits: outlier weights and channels get clipped, error accumulates across layers, and quality drops first on reasoning, math, long context, code and non-English text, even when perplexity looks fine. Mitigations: per-group scales, keeping sensitive layers higher precision, AWQ-style scaling, QAT.

**11. What would you monitor for an LLM application?**
System metrics (latency percentiles, TTFT, errors, rate limits, throughput), cost (tokens, cost per request and feature, cache hit rate), quality (sampled LLM-judge scores, groundedness, refusal rate, user feedback, task success), safety (flagged content, injection attempts, PII detections), and drift (input topic and length distributions, retrieval scores). Alert on anomalies and review sampled traces weekly. (→ 13.4)

**12. What does LLM observability give you?**
End-to-end visibility into LLM applications: traces of every request through each step (prompt, retrieved context, model call, tool calls, outputs), with tokens, latency, cost, model version and evaluation scores attached, so you can debug why a specific answer was bad. Tools: Langfuse, LangSmith, Arize Phoenix, Datadog/Honeycomb, OpenTelemetry GenAI semantic conventions.

**13. What are guardrails, and how are they built?**
Checks around the model that enforce policy: input guards (PII redaction, injection and jailbreak detection, topic filters) and output guards (schema validation, toxicity, PII leakage, groundedness, off-topic, policy compliance). Implement with classifiers (Llama Guard-style), rules and regex, LLM judges for nuanced checks, and frameworks (NeMo Guardrails, Guardrails AI). Decide actions per violation: block, redact, regenerate or escalate; measure false positives. (→ 12.3)

**14. How do you filter unsafe AI outputs?**
Run outputs (streamed in chunks or complete) through moderation classifiers by category (hate, sexual, violence, self-harm), PII detectors, and custom policy checks; apply per-category thresholds; block, mask or regenerate on violation; log for review; and tune thresholds with labeled data to balance over-blocking against misses. For streaming, buffer briefly or moderate incrementally.

**15. How do you estimate what an AI feature will cost to run?**
Requests/day × (input tokens × input price + output tokens × output price), including hidden calls (query rewriting, reranking, judges, retries, tool loops), embeddings and vector DB costs, and for self-hosting, GPU-hours from benchmarked throughput plus headroom. Model growth and apply discounts (caching, batch APIs). (→ 15.2)

**16. What are the main levers for cutting inference cost?**
Route to the smallest adequate model; prompt caching; shorter prompts and fewer retrieved chunks; cap output length; response and semantic caching; batch APIs for offline jobs; distill a fine-tuned small model for high-volume tasks; and for self-hosting, quantization, continuous batching, higher utilization and spot or reserved capacity. (→ 7.7)

**17. How do you A/B test an LLM feature?**
Randomize users (not requests) into variants; define a primary metric (task success, retention, thumbs-up rate) plus guardrail metrics (latency, cost, safety, escalation); compute sample size for the expected effect; run long enough for novelty effects to fade; complement with LLM-judge scoring on sampled traffic; and analyze with proper statistics. Offline evals first so only promising variants reach A/B.

**18. How does CI/CD change for AI applications?**
On top of unit and integration tests, every change to prompts, models, retrieval or tools runs an eval suite (deterministic checks and LLM judges) with thresholds that gate merges; results are compared with the baseline because outputs are non-deterministic. Deploys use shadow and canary stages with quality monitoring, and prompts and model versions are treated as deployable artifacts.

**19. How do you version and ship prompts?**
Store prompts in source control or a prompt registry with versions, owners and change history; reference prompt versions explicitly in code; log the prompt version with each request; require eval runs before promoting a version; and support rollback and A/B of prompt versions. Keep prompts tied to the model they were tuned for.

**20. How do you version models and roll back safely?**
Pin exact model versions (dated snapshots, not aliases like "latest"); record the version in logs; test new versions with evals and shadow traffic; roll out gradually behind flags; and keep the previous version deployable for instant rollback. Provider deprecations need migration plans and re-tuned prompts.

**21. How do you rate-limit an LLM API?**
Token buckets per key, user or tenant measured in tokens and requests; separate limits for input and output tokens; priority tiers; queue rather than reject bursts when latency allows; return 429 with Retry-After; and on the client side, respect provider limits with backoff and concurrency control. Distributed limiters use Redis or the gateway.

**22. How do you swap or upgrade models without downtime?**
Run old and new models side by side; evaluate offline; shadow traffic; canary a small percentage with monitoring; gradually shift traffic via flags or the router; keep fallbacks to the old model; for self-hosted, rolling updates with warmed replicas (weights preloaded) behind load balancers.

**23. How do feature flags help AI deployments?**
Toggling models, prompts, features and degraded modes at runtime without redeploying: gradual rollout by user segment, instant kill switches when quality or safety issues appear, A/B experiments, and quick fallback to non-AI paths.

**24. What should you log and trace in an LLM app?**
Trace each request with spans for every step (retrieval, model calls, tool calls, guardrails) including inputs, outputs, tokens, latency, cost, model and prompt versions, using OpenTelemetry or an LLM observability platform. Redact PII before storing, set retention policies, and link traces to user feedback and eval scores.

**25. How do you handle personal data flowing through LLMs?**
Minimize what's sent; detect and redact or tokenize PII before the model (Presidio-style detectors, regex, NER) and re-hydrate after if needed; use providers with zero-retention agreements or self-host for sensitive workloads; scan outputs for leakage; restrict and encrypt logs; and follow GDPR/HIPAA requirements for consent, retention and deletion.

**26. What is an LLM gateway, and why put one in front of providers?**
A central proxy between applications and model providers that handles auth, routing, fallbacks, rate limits, quotas, caching, guardrails, logging and cost tracking in one place, so applications use one consistent API and policy is enforced centrally. (→ 20.12 Q36)

**27. How does token streaming work?**
The server sends each token (or small group) to the client as soon as it is generated instead of waiting for the full response, usually via Server-Sent Events or WebSockets. Each event carries a text delta; the client appends deltas and renders progressively. It doesn't speed up total generation but cuts perceived latency to roughly TTFT.

**28. How do you implement streaming end to end?**
Call the model with streaming enabled; forward deltas from your backend to the client over SSE (or WebSockets) without buffering (disable proxy buffering); handle partial JSON or tool-call deltas by accumulating; support client cancellation to stop generation; apply moderation incrementally; and handle reconnects and timeouts.

**29. What makes vLLM fast?**
An open-source inference engine built around PagedAttention: the KV cache is stored in fixed-size blocks with a block table, removing fragmentation and enabling sharing (prefix caching, parallel sampling). It uses continuous batching at iteration level, plus chunked prefill, speculative decoding, quantization support, tensor and pipeline parallelism, multi-LoRA serving and an OpenAI-compatible server.

**30. What makes SGLang different?**
An inference engine and frontend language focused on structured, multi-call LLM programs. Its RadixAttention keeps KV caches in a radix tree so shared prefixes across requests and calls (few-shot, multi-turn, agent loops) are reused automatically. It also offers fast constrained decoding (compressed finite-state machines for JSON and regex), an efficient scheduler with continuous batching, and strong performance for agentic and structured workloads.

**31. What does TensorRT-LLM optimize?**
NVIDIA's library that compiles models into optimized TensorRT engines: fused and hand-tuned CUDA kernels, FP8/INT4 quantization, in-flight batching, paged KV cache, speculative decoding and multi-GPU parallelism, typically deployed with Triton Inference Server. It often gives top performance on NVIDIA GPUs at the cost of a build step and less flexibility.

**32. How does llama.cpp run big models on ordinary hardware?**
A C/C++ inference engine with no heavy dependencies. It runs quantized models in the GGUF format (2–8-bit k-quants), memory-maps weights for fast loading, uses optimized SIMD kernels for CPUs (AVX, NEON) and backends for Apple Metal, CUDA, Vulkan and others, and can split layers between CPU and GPU. Quantization makes 7–70B models fit in laptop memory.

**33. What does Ollama add on top of llama.cpp?**
A user-friendly wrapper around llama.cpp: it downloads and manages models from a library (with Modelfiles for system prompts and parameters), runs a local server with a simple REST API (and OpenAI-compatible endpoints), loads and unloads models on demand, and picks hardware acceleration automatically. Great for local development; less suited to high-throughput serving.

**34. How do you choose between vLLM, SGLang and TensorRT-LLM?**
*vLLM*: broad model support, mature community, easy deployment; a strong default. *SGLang*: heavy prefix reuse (multi-turn, agents, few-shot), structured output, high-performance serving of DeepSeek-style and MoE models. *TensorRT-LLM*: squeezing maximum throughput and latency on NVIDIA hardware when you can invest in engine builds. Benchmark all on your models and traffic.

**35. Which SLAs and metrics matter for production AI?**
Latency (TTFT and end-to-end p50/p95/p99, inter-token latency), throughput (requests/s, tokens/s), availability (e.g. 99.9%), error rate, cost per request, and quality SLOs (eval scores, groundedness, task success), plus safety metrics. Goodput (requests meeting the SLO) captures the latency–throughput trade-off.

**36. Cloud vs on-device inference: what are the trade-offs?**
*Cloud*: biggest models and best quality, easy updates, central monitoring; but network latency, per-token cost, connectivity dependence and data leaving the device. *On-device*: privacy, offline use, low latency, no per-call cost; but small models, limited memory and battery, fragmented hardware and harder updates. Hybrid routing gets the best of both.

**37. How do you fall back when the main model is down or rate-limited?**
Detect failures quickly (timeouts, 429/5xx, health checks); retry with backoff for transient errors; circuit breaker; route to an alternate provider or region with an equivalent model, then a smaller model, then cached or canned responses; keep prompts portable and test fallbacks in CI; queue non-urgent work.

**38. How do you get structured output reliably at scale?**
Prefer native structured-output or JSON-schema modes and constrained decoding (guaranteed valid syntax); define schemas with Pydantic; validate semantics (value ranges, cross-field rules); on failure, retry with the validation error; keep schemas simple (flat, few optional fields); and monitor parse-failure rates.

**39. How do you handle long contexts efficiently in production?**
Retrieve only what's needed instead of sending everything; compress context (summaries, extractive compression like LLMLingua, dropping old tool outputs); put stable content first for prefix caching; chunked prefill for long prompts; KV cache quantization; and use long-context models only where whole-document reasoning is necessary.

**40. What is semantic routing, and how do you build it?**
Routing requests by meaning to the right model, prompt or pipeline. Implement with embedding similarity to labeled example utterances per route, a small classifier, or an LLM router; route by intent (FAQ vs coding vs refund) or difficulty (simple → cheap model, complex → frontier). Measure routing accuracy and quality versus cost, with a fallback route for low confidence.

**41. How do you keep API keys and secrets safe in LLM apps?**
Store secrets in a secret manager (Vault, AWS Secrets Manager), never in code, prompts or logs; inject at runtime; rotate regularly; use per-service scoped keys and short-lived tokens; keep provider keys server-side (never in clients); tools receive credentials from the harness, not from the model's context; and scan repos and logs for leaks.

**42. Scenario: latency spikes every day at peak. How do you stabilize it?**
Find where time goes (queueing, provider latency, long prompts). Then: provisioned or reserved capacity, multiple providers or regions with load balancing, request prioritization and queueing, prompt caching, shorter prompts and outputs, routing simple requests to smaller models, autoscaling on queue depth for self-hosted, and timeouts with fallback.

**43. Scenario: p99 latency doubled after a deploy, but the model didn't change. How do you find the cause?**
Compare traces before and after by stage. Likely culprits: longer prompts (template change, more retrieved chunks or history), output length increase, lost prompt-cache hits (prefix changed, e.g. a timestamp moved to the top), new sequential calls (extra guardrail or tool), retry storms, connection pooling or timeout config changes, or a dependency (vector DB) slowing down. Roll back if needed, then bisect the change.

**44. Scenario: the LLM bill is too high. How do you cut it without hurting quality?**
Attribute cost by feature and call type first. Then: model routing, prompt caching, trimming prompts and context, capping outputs, response caching, batch APIs for offline work, removing redundant calls (judges on every request, unnecessary retries), and distilling high-volume tasks into a fine-tuned small model, verifying each change on the eval set.

**45. Scenario: you hit provider rate limits at peak. What do you do?**
Client-side token-aware rate limiting and concurrency caps; queue and smooth bursts; exponential backoff with jitter on 429; request higher limits or provisioned throughput; spread load across keys, regions or providers; cache responses; reduce tokens per request; and prioritize interactive traffic over batch.

**46. Scenario: you need to move off a single LLM provider with zero downtime. How?**
Introduce an abstraction layer or gateway with a common API; maintain provider-specific prompt variants tested against your eval set; run the new provider in shadow, then canary, then gradual traffic shift; keep both active for failover; and watch quality, latency and cost per provider.

**47. Scenario: the system handles 100 requests/s but fails at 5,000. How do you scale it?**
Load-test to find the bottleneck (app servers, connection pools, database, vector DB, provider limits, GPUs). Then: async I/O and stateless horizontally scaled services; connection pooling; queues for async work with backpressure; caching; autoscaling (on queue depth for GPU services); rate limiting and load shedding for overload; and capacity agreements with providers.

**48. Scenario: a traffic spike takes the service down. How do you survive peaks?**
Admission control and load shedding (reject or queue low-priority requests early); autoscaling with pre-warmed capacity; graceful degradation (smaller models, cached responses, disabling expensive features); queue-based buffering; circuit breakers to protect dependencies; and capacity planning for known peaks.

**49. Scenario: one provider's outage took down everything. How do you remove single points of failure?**
Multi-provider and multi-region routing with health checks and automatic failover; self-hosted fallback models for critical paths; circuit breakers; cached and degraded modes; redundant vector stores and databases; regular failover drills; and dependency mapping to find other single points of failure.

**50. Scenario: a chain of LLM calls fails whenever one step breaks. How do you make it resilient?**
Make each step retryable and idempotent with timeouts; validate outputs between steps; per-step fallbacks (alternate model, simpler logic, skip optional steps); durable workflow execution with checkpoints (e.g. Temporal) so failures resume instead of restart; partial results when possible; and alert with trace context.

**51. Scenario: nobody can tell which pipeline step is failing. How do you add visibility?**
Instrument every step with distributed tracing (OpenTelemetry spans or an LLM observability tool) capturing inputs, outputs, latency, tokens, errors and versions; propagate a request ID; structured logs; per-step metrics and dashboards; automated eval scores on sampled traces; and alerts on per-step error and latency anomalies.

**52. Scenario: accuracy fell sharply after quantization. How do you win it back?**
Find which tasks degraded. Use a better method (AWQ or GPTQ with a representative calibration set from your domain); smaller group sizes; keep sensitive layers (embeddings, LM head, first and last layers) at higher precision; try FP8 instead of INT4; use QAT or quantization-aware fine-tuning (e.g. LoRA on top of the quantized model); or choose a larger model quantized more aggressively instead of a small model.

**53. Scenario: one broken AI component can take down the whole platform. How do you contain failures?**
Isolate components (bulkheads, separate resource pools), timeouts and circuit breakers on every AI dependency, defined fallback behavior per feature (non-AI path, cached results, reduced functionality), async processing for non-critical work, feature flags as kill switches, and chaos testing to verify that failures stay contained.

## 20.12 Design Rounds


For each design: clarify requirements first (users, scale, latency, quality bar, data sensitivity), then cover architecture, the 2–3 hardest problems, evaluation and cost. The outlines below give the skeleton to talk through; Part 15 has the full framework and three worked designs.

**1. Design a voice agent that holds natural real-time conversations over the phone or in a browser.**
*Pipeline*: client audio over WebRTC → voice activity detection (VAD) → streaming ASR → turn detection → LLM (streaming, with tools) → sentence chunking → streaming TTS → audio back. *Hard parts*: end-to-end latency under ~800 ms (stream every stage, start TTS on the first sentence, co-locate services, speculative generation on partial transcripts); barge-in (stop TTS and cancel generation when the user speaks); turn-taking (semantic end-of-turn models, not just silence); tool latency (filler phrases). *Alternative*: native speech-to-speech model for lower latency, less control. *Metrics*: time to first audio, interruption handling, ASR word error rate, task success, call containment.

**2. Design a ChatGPT-style assistant end to end, from training data to serving.**
*Data*: web crawl, code, books → filtering, dedup, decontamination → tokenizer. *Pretraining*: decoder-only transformer, 3D/FSDP parallelism, checkpointing, monitoring loss and MFU. *Post-training*: SFT → preference optimization (RLHF/DPO) → RL on verifiable tasks → safety tuning; extensive evals and red-teaming. *Serving*: API gateway (auth, rate limits, moderation) → router → inference fleet (continuous batching, paged KV cache, prefix caching, speculative decoding, quantization, TP across GPUs) → streaming SSE. *Product*: conversation storage, memory, tools (search, code, files), safety classifiers, feedback collection feeding the data flywheel. *Metrics*: TTFT, tokens/s, cost per token, quality evals, user satisfaction.

**3. Design a chat-with-your-documents product.**
Upload → parse (layout-aware, OCR) → chunk → embed → vector + keyword index with doc IDs. Query: rewrite with chat history → hybrid retrieve → rerank → prompt with citations → stream answer → show sources. *Hard parts*: parsing quality, chunking, grounding and "not found" behavior, per-user isolation. *Eval*: retrieval recall@k, faithfulness, answer correctness on a labeled set. (→ 15.3)

**4. Design a company-wide knowledge assistant over about 10M documents that respects each user's permissions.**
Connectors with incremental sync; ACLs stored per chunk and refreshed independently of content; hybrid sharded index (≈100M chunks → compressed vectors, IVF-PQ or DiskANN, or tenant/source partitions); permission filters applied *inside* retrieval; reranker; LLM with citations; no cross-user answer caching; audit logs. *Hard parts*: permission freshness, scale and cost of embedding, conflicting and stale documents (authority and recency metadata), indirect prompt injection from documents. (→ 15.3)

**5. Design the memory system for a personal assistant.**
*Layers*: working context (current conversation), session summaries, long-term profile facts (preferences, people, projects) as structured records, and episodic memory (past conversations, embedded for retrieval). *Write path*: after each turn, an extraction step proposes durable facts; dedupe and update instead of append; respect sensitive-data rules and user consent. *Read path*: load the profile always; retrieve relevant episodes by similarity and recency. *Controls*: user can view, edit and delete; expiry for stale facts; no inference of sensitive attributes. *Eval*: recall accuracy, wrong-memory rate, user corrections.

**6. Design an agent that researches a question across many sources and writes a cited report.**
Orchestrator plans the question into sub-questions → parallel subagents search the web or internal sources, read pages, extract findings with citations → orchestrator checks coverage, launches follow-up searches → synthesis writes a report with sources → a verification pass checks claims against cited pages. *Hard parts*: source quality and diversity, citation accuracy, deduplication, cost control (budget per run), time limits, prompt injection from web pages. *Eval*: factual accuracy, citation correctness, coverage versus expert reports, cost and latency.

**7. Design a customer-support system built from cooperating agents.**
Triage agent classifies intent and urgency → specialist agents (billing, technical, orders) with scoped tools → policy enforcement in tool code → escalation agent hands off to humans with a summary. Shared conversation state and customer context; human-in-the-loop for refunds over a threshold. *Eval*: resolution rate, policy-violation rate, escalation precision, CSAT, handle time; simulated customers for offline testing. (→ 15.4)

**8. Design an assistant that runs on a phone or laptop without the cloud.**
Small quantized model (1–4B, 4-bit) running with an on-device runtime (Core ML, MLX, llama.cpp, ExecuTorch, ONNX Runtime) using the NPU/GPU; local retrieval over on-device data; tool calls to OS APIs (calendar, messages) with permissions. Hybrid routing: easy or private requests on device, hard ones to the cloud with user consent. *Hard parts*: memory and battery limits, thermal throttling, model updates (ship LoRA adapters instead of full models), privacy. *Metrics*: latency, tokens/s, battery per query, on-device success rate.

**9. Design search across text, images and video.**
Ingest media → generate embeddings in a shared space (CLIP/SigLIP for images; sampled video frames plus ASR transcripts for video) → also generate captions, OCR and tags for text search → vector index plus keyword index plus metadata. Query (text or image) → embed → hybrid retrieval across modalities → rerank (cross-modal model) → results with timestamps for video segments. *Hard parts*: video cost (keyframe sampling, scene detection), storage, freshness, moderation.

**10. Design an internal platform that serves open-weights LLMs to many teams.**
Gateway (auth, quotas, priority classes) → router with prefix/KV-aware load balancing → model replicas running vLLM/SGLang/TensorRT-LLM (continuous batching, paged KV, prefix caching, chunked prefill, FP8) with tensor parallelism for large models → autoscaling on queue depth and KV utilization → multi-LoRA for tenant fine-tunes → observability (TTFT/ITL histograms, tokens/s, preemptions). Weights on fast storage to cut cold starts; disaggregated prefill/decode at large scale. (→ 15.5)

**11. Design a platform for evaluating LLMs and LLM applications.**
Versioned dataset registry → runner that executes model/prompt/pipeline configs in parallel with output caching → graders (deterministic checks, validated LLM judges, human review UI with agreement tracking) → results store with per-slice metrics, confidence intervals and run diffs → CI gating on regressions → online sampling of production traces into new datasets. (→ 15.6)

**12. Design an image generation service at consumer scale.**
Prompt → safety filter → optional prompt enhancement LLM → queue (GPU jobs are seconds long) → latent diffusion model workers (batched, fewer steps with distilled samplers, FP16/FP8) → VAE decode → output safety classifier → watermark and provenance metadata (C2PA) → CDN. Features: variations, upscaling, inpainting. *Hard parts*: GPU cost and queueing, latency (distilled few-step models), abuse prevention (NSFW, real people, copyrighted characters), fair scheduling across users and tiers.

**13. Design a service that generates songs from a prompt.**
Text prompt or lyrics → safety and copyright filters (block named artists and copyrighted lyrics) → model generating audio tokens (neural audio codec tokens via an autoregressive transformer, or latent diffusion over spectrograms/latents) conditioned on style, lyrics and duration → vocal and instrument synthesis → codec decode → mastering → watermark. *Hard parts*: long-range musical structure, lyric alignment, generation time (stream the first seconds), copyright and training-data provenance, near-duplicate detection against existing songs.

**14. Design a text-to-video service.**
Prompt → safety → prompt rewriting → diffusion transformer over spatio-temporal latent patches (video VAE compresses frames) → multi-GPU generation (sequence parallelism, minutes per clip) → upscaling and frame interpolation → safety classifiers on frames → watermarking and C2PA metadata → delivery. *Hard parts*: enormous compute (queue, priority tiers, quotas), temporal consistency, latency expectations, misuse (deepfakes of real people), storage and bandwidth.

**15. Design an autonomous coding agent.**
Harness with tools: file read/search (grep, glob, AST index), edit/patch, shell (sandboxed), tests, git. Loop: understand task → explore repo → plan → edit → run tests and linters → read errors → iterate → summarize diff for review. Context management: repo map, retrieval of relevant files, compaction, subagents for exploration. Safety: sandbox, permission prompts for risky commands, no production credentials. *Eval*: SWE-bench-style task success, test pass rate, human review acceptance, cost per task.

**16. Design AI code completion plus automated code review.**
*Generation*: IDE plugin with low-latency completion (small model, fill-in-the-middle, speculative decoding) plus chat/agent mode with repo retrieval. *Review*: on PR open, fetch diff and related files → static analysis and tests → LLM reviewer comments on bugs, security and style with line anchors → severity ranking → developer feedback (accept/dismiss) feeds evals. *Hard parts*: false-positive noise (precision over recall), context for large diffs, secrets in code. *Metrics*: suggestion acceptance rate, comment usefulness, bugs caught.

**17. Design an AI content moderation pipeline.**
Tiered: cheap filters (hash matching for known bad content, keyword and regex) → fast classifiers per policy category → LLM judge with the written policy for borderline cases → human review queue for appeals and uncertain cases. Policies versioned; thresholds per category and market; feedback loop from human decisions to retrain. *Metrics*: precision/recall per category, review volume, latency, appeal overturn rate. *Hard parts*: adversarial evasion, cultural context, reviewer wellbeing.

**18. Design a real-time recommendation system and explain where LLMs fit.**
Candidate generation (two-tower embeddings with ANN, collaborative filtering, trending) → ranking model (gradient boosting or deep model on user, item and context features from a feature store with real-time event streams) → re-ranking for diversity, freshness and business rules → serve under ~100 ms. LLMs mostly offline: item enrichment, embeddings, explanations, cold-start descriptions. *Metrics*: CTR, conversion, watch time, diversity; A/B tests.

**19. Design an AI email assistant.**
Connect via OAuth to the mailbox; ingest and index emails (embeddings plus metadata); features: triage and prioritization (classifier), summaries of threads, draft replies in the user's style (few-shot from sent mail), search Q&A, scheduling via calendar tools. Drafts only by default; sending requires user approval. *Hard parts*: privacy and data retention, prompt injection inside incoming emails, style personalization, latency for large mailboxes.

**20. Design a clinical decision-support assistant.**
Clinician-facing decision support, not autonomous diagnosis. Inputs: structured EHR data, notes, labs, images → RAG over vetted clinical guidelines and literature → differential diagnosis with evidence citations and confidence → clinician reviews and decides. Guardrails: scope limits, uncertainty display, contraindication checks, audit logging, HIPAA-compliant hosting, bias evaluation across demographics. Regulatory path (medical device rules). *Eval*: expert-validated case sets, calibration, safety-critical error rates.

**21. Design a fraud detection system that uses LLMs where they actually help.**
Core real-time scoring stays with fast ML models (gradient boosting, graph features) on transaction streams under tight latency. LLMs add value around it: summarizing cases for investigators, extracting signals from unstructured text (support chats, descriptions), generating explanations, and agentic investigation tools. *Hard parts*: latency, adversaries adapting, class imbalance, explainability for regulators. *Metrics*: precision/recall at operating thresholds, dollar loss prevented, investigator time saved.

**22. Design a pipeline that pulls structured data out of messy documents.**
Ingest → classify document type → parse (OCR or VLM for scans and layouts) → schema-specific extraction with constrained JSON output → validation rules (totals add up, dates valid, cross-field checks) → confidence scoring → low-confidence fields to a human review UI → corrections become training and eval data. *Metrics*: field-level precision/recall, straight-through processing rate, review time.

**23. Design natural-language querying over a warehouse with thousands of tables.**
Schema retrieval is the core problem: index table and column descriptions, sample values, and past queries; retrieve the relevant tables for each question (embedding + keyword + join graph). Then generate SQL with examples of similar verified queries, validate (parse, permission check, read-only, cost limits via EXPLAIN), execute, and self-correct on errors. Semantic layer or metrics definitions for business terms. *Eval*: execution accuracy on a gold question set; show the SQL to users for trust.

**24. Design an adaptive tutoring assistant.**
Learner model (skills mastered, misconceptions, pace) updated from interactions; content RAG over curriculum materials; tutoring LLM that asks questions and gives hints rather than answers (Socratic prompting); adaptive scheduling (spaced repetition); progress dashboards for learners and teachers. Guardrails for minors, accuracy checks on explanations. *Metrics*: learning gains (pre/post tests), engagement, retention.

**25. Design a system that migrates a large codebase automatically.**
Static analysis to build the dependency graph and plan migration order → deterministic codemods where possible (AST transforms) → LLM agent for the rest, file by file, with context of APIs and examples → compile, type-check and run tests after each change → iterate on failures → small reviewable PRs. *Hard parts*: test coverage gaps (generate characterization tests first), behavior equivalence, large-scale orchestration. *Metrics*: % files migrated automatically, test pass rate, reviewer edits.

**26. Design an AI contract review tool for lawyers.**
Ingest contracts → parse with layout and clause segmentation → clause classification and extraction (parties, dates, obligations, risky clauses) → compare against playbook positions via RAG over precedent clauses → flag deviations with citations and suggested redlines → lawyer review UI. *Hard parts*: precision on high-stakes clauses, confidentiality (private deployment), explainability, versioning. *Eval*: clause-level precision/recall against lawyer labels.

**27. Design a chatbot that remembers users across sessions.**
Session store for recent conversations; post-session summarization; fact extraction into a user profile store; episodic vector store of past sessions; at session start, load the profile and retrieve relevant past episodes; let users view and delete memory; guard against storing sensitive data and against memory poisoning. *Eval*: correct recall, contradiction rate, user satisfaction.

**28. How do you trade latency against quality when designing AI systems?**
Set latency budgets per stage. Use model routing (small models for easy requests), streaming, parallel calls, caching, fewer retrieved chunks, speculative decoding, and async processing for non-interactive work. Measure the quality curve against latency on an eval set and choose the operating point per use case; offer "fast" vs "thorough" modes.

**29. Which caching layers would you put in an LLM application?**
Layers: provider prompt caching (stable prefix first), exact-match response cache keyed on normalized prompt + model + parameters, semantic cache for similar queries (with a tuned threshold and per-tenant scope), embedding cache, retrieval-result cache, and tool-result cache. Set TTLs and invalidation on data changes; never share personalized answers across users.

**30. How do you design rate limits and cost controls for AI APIs?**
Token-aware rate limits (tokens per minute, not just requests) per user, team and API key using token buckets; budgets and alerts per team; quota tiers; request size caps (max input and output tokens); priority queues; cost attribution through tags in a gateway; and dashboards of cost per feature.

**31. How do you plan failover and fallbacks for AI services?**
Timeouts and retries with backoff and jitter; circuit breakers per provider; fallback chain (primary model → alternate provider or region → smaller model → cached or canned response); keep prompts compatible across models and test fallbacks regularly; route by health checks; graceful messaging to users.

**32. How do you make an AI system highly available and fault tolerant?**
Remove single points of failure: multiple model providers or regions, replicated vector stores and databases, stateless app servers behind load balancers, durable queues for async work, health checks and automatic failover, idempotent operations, checkpointed long tasks, chaos testing, and SLOs with error budgets.

**33. How should an AI product behave when the model is down?**
Define degraded modes ahead of time: switch to a smaller or alternate model, serve cached answers, fall back to non-AI features (keyword search instead of RAG answers, rule-based routing), queue requests for later, and show clear user messaging. Feature flags to switch modes quickly; keep the core product usable without AI.

**34. What matters when deploying AI systems across several regions?**
Data residency and regulatory constraints (keep EU data in the EU); model availability per region; GPU capacity differences; latency-based routing; replicating vector indexes and keeping them consistent; failover between regions; and per-region cost.

**35. Design product search for an online store.**
Query understanding (spell correction, intent, attribute extraction such as color, size and price via a small model) → hybrid retrieval (BM25 + embeddings over product text and images) → learning-to-rank on behavioral signals → personalization → filters and facets. LLMs offline for catalog enrichment and attribute extraction, synonyms, and online optionally for conversational shopping. Latency target ~100 ms without LLMs in the hot path. *Metrics*: conversion, zero-result rate, CTR, revenue per search.

**36. Design an organization-wide AI gateway in front of all LLM providers.**
A single endpoint (often OpenAI-compatible) in front of all providers: auth and API key management, per-team quotas and budgets, routing and fallbacks across providers, caching, PII redaction and guardrails, logging and tracing, cost attribution, model allow-lists, and prompt/response retention policies. Must be low-latency, highly available and support streaming.

**37. How would you design RAG to handle sources that contradict each other?**
Attach authority, owner and effective-date metadata; rank by authority and recency; detect conflicts (multiple sources with different claims on the same entity); instruct the model to present both with dates and sources when it can't resolve them; give content owners a conflict report; and retire superseded documents.

**38. How do you plan capacity for an AI system?**
Estimate peak QPS, input and output token distributions, and latency SLOs; benchmark tokens/s per GPU or replica at that SLO with your traffic shape; compute required replicas with headroom (1.5–2×) and redundancy; for APIs, check rate limits and negotiate capacity; model growth; and load-test before launch.

**39. Design a platform where each business can configure its own chatbot.**
Per-tenant configuration (system prompt, persona, tools, knowledge base); ingestion pipeline per tenant into a partitioned vector store; strict tenant isolation in retrieval, caching and logs; shared model serving with optional per-tenant LoRA adapters; usage metering and quotas; a dashboard for analytics and conversation review; embeddable widget and APIs; guardrails configurable per tenant.

**40. Design a meeting summarizer that processes thousands of meetings a day.**
Recording ingestion → queue → batch ASR with speaker diarization (GPU workers) → transcript cleanup → chunked summarization (map-reduce over long meetings) → extraction of decisions, action items and owners as structured output → delivery to calendar, email or chat → searchable archive with RAG. Async processing with SLAs (summary within N minutes); batch APIs to cut cost; consent and privacy controls. *Eval*: human ratings, action-item precision/recall.

**41. Design a notification system that ranks what to send instead of sending everything.**
Event ingestion → features (user context, relationships, past engagement, urgency) → ranking model scoring relevance and urgency → policies (quiet hours, rate limits per user, bundling into digests) → channel selection (push, email, in-app) → feedback loop on opens and dismissals. LLMs can summarize bundles and classify urgency of free-text events. *Metrics*: engagement, opt-out rate, missed-critical-alert rate.

**42. Design anomaly detection for cloud infrastructure, with an AI assistant for on-call engineers.**
Metrics, logs and traces streams → time-series anomaly detectors (seasonal baselines, statistical and ML models) → correlation across services using the dependency graph → alert deduplication → LLM agent summarizes incidents, queries logs, suggests root causes and runbook steps → on-call review. *Hard parts*: alert fatigue (precision), seasonality, cold start for new services. *Metrics*: precision, time to detect, time to resolve.

**43. Design document processing for a bank or other financial institution.**
Secure ingestion (encryption, private deployment or approved cloud) → classification → OCR/VLM parsing → schema extraction with validation rules → cross-checks against core systems → human review for low confidence and high-value items → audit trail of every extraction and decision → retention policies. Compliance: model risk management documentation, explainability, access controls. *Metrics*: accuracy per field, straight-through rate, processing time.

**44. Design a dynamic pricing engine.**
Demand forecasting models (features: history, seasonality, competitor prices, inventory, events) → price elasticity estimation → optimization under business constraints (margins, price floors and ceilings, fairness rules) → controlled experiments to measure impact → guardrails against extreme or discriminatory prices → human approval for large changes. LLMs assist with competitor data extraction and explanations, not the core optimization.

**45. Design resume screening for about 100K applications a week, with fairness in mind.**
Parse resumes (layout-aware) → structured extraction (skills, experience) → match against job requirements with transparent criteria → rank and shortlist → human recruiters make decisions. Fairness: remove protected attributes and proxies, audit outcomes across groups (adverse impact ratios), document the model, comply with hiring laws (NYC Local Law 144, EU AI Act high-risk). Batch processing for throughput; candidate explanations and appeal path.

**46. Design a voice assistant like a smart speaker.**
Wake word detection on device → streaming ASR → NLU/LLM with tools (smart home, calendar, search) → response generation → TTS. Hybrid on-device/cloud for privacy and latency; context and memory per user; voice identification for personalization; barge-in support. *Metrics*: latency, wake-word false accept/reject, task success. (See also question 1.)

**47. Design a system where multiple agents collaborate on long tasks.**
Orchestrator decomposes the task into a dependency graph → assigns subtasks to specialist agents with scoped tools → shared state store (blackboard) with typed artifacts → parallel execution where independent → verification agent checks outputs → human approval at gates → durable execution with checkpoints and retries. Observability: per-agent traces, cost, failures. Guard against error propagation with validation between steps.

**48. Design real-time transcription for many concurrent audio streams.**
Clients stream audio over WebSocket/WebRTC → load balancer with sticky sessions → streaming ASR workers on GPUs (batching many streams per GPU) → partial and final transcripts pushed back → optional diarization, punctuation and translation → storage. Autoscale on active streams; handle reconnects with buffering; monitor latency and word error rate per language.

**49. Design moderation for live video streams.**
Sample frames and audio segments every few seconds → fast classifiers (nudity, violence, weapons; ASR + text toxicity) → risk scoring with stream context → escalate to more expensive models or human moderators → actions (blur, warning, cut stream) within seconds. Prioritize by audience size and risk; handle scale with GPU batching; feedback loop from human decisions. *Metrics*: time to action, precision/recall, reviewer load.

## 20.13 Hands-On Coding


These are short reference implementations to practice from memory. Several build on Part 16. Assume helper functions `llm(prompt) -> str`, `chat(messages, tools=None)`, and `embed(list_of_texts) -> np.ndarray` (normalized rows) where shown.

**1. Code a minimal RAG pipeline with embeddings and a vector store.**
```python
import numpy as np
class RAG:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vecs = embed(chunks)                     # (N, d), L2-normalized
    def retrieve(self, q, k=4):
        s = self.vecs @ embed([q])[0]
        return [self.chunks[i] for i in np.argsort(-s)[:k]]
    def answer(self, q):
        ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(self.retrieve(q)))
        return llm(f"Answer only from the context and cite [ids]. "
                   f"If the answer isn't there, say so.\n\n{ctx}\n\nQuestion: {q}")
```
In production, swap the in-memory matrix for a vector DB (pgvector, Qdrant) and add a reranker.

**2. Code a small agent with a calculator and a search tool.**
Use the agent loop in 16.13 with tools such as:
```python
import ast, operator as op
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow}
def calculator(expr: str) -> float:              # safe eval, no exec
    def ev(n):
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.BinOp): return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval").body)
TOOLS = {"calculator": calculator, "web_search": lambda query: search_api(query)[:3]}
```

**3. Code semantic search with embeddings and cosine similarity.**
```python
def semantic_search(query, docs, doc_vecs, k=5):
    q = embed([query])[0]
    sims = doc_vecs @ q / (np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(q))
    top = np.argsort(-sims)[:k]
    return [(docs[i], float(sims[i])) for i in top]
```

**4. Code three chunkers: fixed-size, recursive and semantic.**
```python
def fixed(text, size=1000, overlap=150):
    return [text[i:i+size] for i in range(0, len(text), size - overlap)]

def recursive(text, size=1000, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size: return [text]
    for sep in seps:
        if sep in text:
            out, cur = [], ""
            for part in text.split(sep):
                piece = part + sep
                if len(cur) + len(piece) > size and cur:
                    out.append(cur); cur = ""
                if len(piece) > size: out += recursive(piece, size, seps[1:])
                else: cur += piece
            return out + ([cur] if cur else [])
    return fixed(text, size, 0)

def semantic(sentences, threshold=0.75):
    v = embed(sentences); chunks, cur = [], [sentences[0]]
    for i in range(1, len(sentences)):
        if v[i] @ v[i-1] < threshold:            # topic shift
            chunks.append(" ".join(cur)); cur = []
        cur.append(sentences[i])
    return chunks + [" ".join(cur)]
```

**5. Code a prompt template class that checks its variables.**
```python
import string
class PromptTemplate:
    def __init__(self, template: str):
        self.t = string.Template(template)
        self.vars = {m[1] or m[2] for m in string.Template.pattern.findall(template) if m[1] or m[2]}
    def render(self, **kw):
        missing = self.vars - kw.keys()
        if missing: raise KeyError(f"missing variables: {missing}")
        return self.t.substitute({k: str(v) for k, v in kw.items()})
p = PromptTemplate("Summarize for $audience:\n<doc>\n$doc\n</doc>")
```
Production versions add versioning, escaping of user content, and tests (or use Jinja2 with autoescape off and explicit delimiters).

**6. Code an LLM-as-judge evaluation loop.**
```python
import json
JUDGE = """You are grading an answer against a reference.
Question: {q}\nReference: {ref}\nAnswer: {ans}
First explain briefly, then output JSON: {{"correct": true|false, "reason": "..."}}"""
def judge(q, ref, ans):
    out = llm(JUDGE.format(q=q, ref=ref, ans=ans))
    return json.loads(out[out.index("{"): out.rindex("}") + 1])
def evaluate(system, dataset):
    results = [judge(x["q"], x["ref"], system(x["q"])) for x in dataset]
    acc = sum(r["correct"] for r in results) / len(results)
    return acc, [r for r in results if not r["correct"]]   # failures for error analysis
```
Validate the judge against ~100 human labels before trusting it, and add a bootstrap CI.

**7. Code a streaming chat endpoint.**
```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
app = FastAPI()
@app.post("/chat")
async def chat_endpoint(req: dict):
    async def gen():
        async for delta in model_stream(req["messages"]):     # provider SDK stream
            yield f"data: {json.dumps({'delta': delta})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
```

**8. Code a tiny vector index from scratch.**
```python
import heapq
class VectorIndex:
    def __init__(self, dim): self.ids, self.vecs = [], np.empty((0, dim), dtype=np.float32)
    def add(self, id_, v):
        v = np.asarray(v, np.float32); v /= np.linalg.norm(v)
        self.ids.append(id_); self.vecs = np.vstack([self.vecs, v])
    def search(self, q, k=5):
        q = np.asarray(q, np.float32); q /= np.linalg.norm(q)
        s = self.vecs @ q
        idx = np.argpartition(-s, min(k, len(s)) - 1)[:k]
        return sorted(((float(s[i]), self.ids[i]) for i in idx), reverse=True)
```
To scale, add IVF: k-means the vectors into clusters and search only the `nprobe` closest clusters.

**9. Code conversation memory with a sliding window and a running summary.**
```python
class Memory:
    def __init__(self, max_turns=8, max_tokens=3000):
        self.summary, self.turns = "", []
        self.max_turns, self.max_tokens = max_turns, max_tokens
    def add(self, role, text):
        self.turns.append({"role": role, "content": text})
        while len(self.turns) > self.max_turns or count_tokens(self.turns) > self.max_tokens:
            old = self.turns.pop(0)                         # evict oldest into the summary
            self.summary = llm(f"Update this summary with the new message.\n"
                               f"Summary: {self.summary}\nMessage: {old}")
    def messages(self, system):
        sys = system + (f"\n\nConversation so far: {self.summary}" if self.summary else "")
        return [{"role": "system", "content": sys}] + self.turns
```
(Summarize in batches in production to save calls.)

**10. Code a grounding check that catches unsupported claims.**
```python
def check_grounding(answer, context):
    claims = json.loads(llm(f"List the factual claims in this answer as a JSON array of strings:\n{answer}"))
    verdicts = []
    for c in claims:
        v = llm(f"Context:\n{context}\n\nIs this claim fully supported by the context? "
                f"Answer SUPPORTED or UNSUPPORTED.\nClaim: {c}")
        verdicts.append((c, "UNSUPPORTED" not in v))
    unsupported = [c for c, ok in verdicts if not ok]
    return len(unsupported) == 0, unsupported
def safe_answer(q, context, retries=1):
    for _ in range(retries + 1):
        ans = llm(f"Answer only from context.\n{context}\nQ: {q}")
        ok, bad = check_grounding(ans, context)
        if ok: return ans
        context += f"\n(Do not claim: {bad})"
    return "I couldn't find a well-supported answer in the provided documents."
```

**11. Code retries with exponential backoff and jitter.**
```python
import random, time
RETRYABLE = {429, 500, 502, 503, 504}
def with_retry(fn, max_tries=6, base=0.5, cap=30):
    for attempt in range(max_tries):
        try:
            return fn()
        except APIError as e:
            if e.status not in RETRYABLE or attempt == max_tries - 1: raise
            delay = e.retry_after or min(cap, base * 2 ** attempt)
            time.sleep(random.uniform(0, delay))           # full jitter
```

**12. Code a tool registry that validates and dispatches function calls.**
```python
import jsonschema
class ToolRegistry:
    def __init__(self): self.tools = {}
    def register(self, name, fn, schema, description):
        self.tools[name] = (fn, schema)
        return {"name": name, "description": description, "input_schema": schema}
    def handle(self, call):                     # call has .id, .name, .arguments (dict)
        if call.name not in self.tools:
            return {"tool_call_id": call.id, "content": f"ERROR: unknown tool {call.name}"}
        fn, schema = self.tools[call.name]
        try:
            jsonschema.validate(call.arguments, schema)
            result = fn(**call.arguments)
            return {"tool_call_id": call.id, "content": json.dumps(result)[:8000]}
        except Exception as e:
            return {"tool_call_id": call.id, "content": f"ERROR: {e}"}
```

**13. Code a reranking step for search results.**
```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
def rerank(query, docs, top_n=5):
    scores = reranker.predict([(query, d) for d in docs])
    return [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])][:top_n]
```
Without a model, a lexical fallback scores term overlap (e.g. BM25) and combines it with the dense score.

**14. Code a PDF-to-chunks parser.**
```python
import fitz  # PyMuPDF
def parse_pdf(path, size=1000, overlap=150):
    chunks = []
    for page_no, page in enumerate(fitz.open(path), start=1):
        text = page.get_text("text")
        for i, piece in enumerate(recursive(text, size)):     # from Q4
            chunks.append({"text": piece, "page": page_no, "source": path, "idx": i})
    return chunks
```
Add OCR for scanned pages and table extraction (pdfplumber, Docling) for real documents.

**15. Code cosine similarity, dot product and Euclidean distance without libraries.**
```python
import math
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(dot(a, a))
def cosine(a, b): return dot(a, b) / (norm(a) * norm(b))
def euclidean(a, b): return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
```

**16. Code token counting and context-budget trimming.**
```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
def n_tokens(text): return len(enc.encode(text))
def fit_messages(system, history, docs, limit=128_000, reserve_output=4_000):
    budget = limit - reserve_output - n_tokens(system)
    kept_docs = []
    for d in docs:                                  # docs ranked by relevance
        if n_tokens(d) > budget * 0.6: continue
        kept_docs.append(d); budget -= n_tokens(d)
    kept_hist = []
    for m in reversed(history):                     # newest turns first
        t = n_tokens(m["content"])
        if t > budget: break
        kept_hist.insert(0, m); budget -= t
    return kept_docs, kept_hist
```
Use each provider's own tokenizer or token-counting endpoint for exact counts.

**17. Code a simple prompt version store.**
```python
import hashlib, datetime
class PromptStore:
    def __init__(self): self.versions = {}           # name -> list of versions
    def publish(self, name, text, author, notes=""):
        v = {"version": len(self.versions.get(name, [])) + 1, "text": text,
             "hash": hashlib.sha256(text.encode()).hexdigest()[:12],
             "author": author, "notes": notes, "created": datetime.datetime.utcnow().isoformat()}
        self.versions.setdefault(name, []).append(v); return v["version"]
    def get(self, name, version=None):
        vs = self.versions[name]
        return vs[-1] if version is None else vs[version - 1]
```
Back it with git or a database, log the prompt hash with every request, and gate `publish` on eval results.

**18. Code a response cache for LLM calls.**
```python
import hashlib, json, time
class LLMCache:
    def __init__(self, ttl=3600): self.store, self.ttl = {}, ttl
    def key(self, model, messages, params):
        return hashlib.sha256(json.dumps([model, messages, params], sort_keys=True).encode()).hexdigest()
    def get_or_call(self, model, messages, params, call):
        k = self.key(model, messages, params)
        hit = self.store.get(k)
        if hit and time.time() - hit[1] < self.ttl: return hit[0]
        out = call(model, messages, **params)
        if params.get("temperature", 1) == 0: self.store[k] = (out, time.time())  # cache deterministic calls
        return out
```

**19. Code a semantic cache.**
```python
class SemanticCache:
    def __init__(self, threshold=0.92): self.vecs, self.answers, self.th = [], [], threshold
    def lookup(self, query):
        if not self.vecs: return None
        q = embed([query])[0]
        sims = np.array(self.vecs) @ q
        i = int(np.argmax(sims))
        return self.answers[i] if sims[i] >= self.th else None
    def store(self, query, answer):
        self.vecs.append(embed([query])[0]); self.answers.append(answer)
```
Scope the cache per tenant, tune the threshold on labeled near-duplicate pairs, and never cache personalized or time-sensitive answers.

**20. Code a basic prompt-injection detector.**
```python
import re
PATTERNS = [r"ignore (all|any|the)? ?(previous|prior|above) (instructions|prompts)",
            r"you are now", r"system prompt", r"disregard .* rules", r"reveal .* (prompt|instructions)",
            r"<\|.*?\|>", r"act as (dan|developer mode)"]
def injection_score(text):
    rule_hits = sum(bool(re.search(p, text, re.I)) for p in PATTERNS)
    clf = injection_classifier(text)            # e.g. a fine-tuned DeBERTa/Prompt-Guard style model, 0..1
    return max(clf, min(1.0, rule_hits * 0.5))
def screen(text, threshold=0.8):
    return "block" if injection_score(text) >= threshold else "allow"
```
Detection is one layer only: the real defense is limiting what the model can do with injected instructions.

**21. Code an output guardrail for PII leaks and off-topic replies.**
```python
PII = {"email": r"[\w.+-]+@[\w-]+\.[\w.]+", "phone": r"\+?\d[\d\s().-]{8,}\d",
       "ssn": r"\b\d{3}-\d{2}-\d{4}\b", "card": r"\b(?:\d[ -]?){13,16}\b"}
def guard_output(answer, allowed_topics_vec, topic_threshold=0.3):
    issues = [name for name, p in PII.items() if re.search(p, answer)]
    on_topic = float(embed([answer])[0] @ allowed_topics_vec) >= topic_threshold
    if not on_topic: issues.append("off_topic")
    if issues:
        redacted = answer
        for name, p in PII.items(): redacted = re.sub(p, f"[{name.upper()}]", redacted)
        return {"ok": False, "issues": issues, "text": redacted if on_topic else FALLBACK_MESSAGE}
    return {"ok": True, "issues": [], "text": answer}
```

**22. Code a researcher–writer–critic multi-agent loop.**
```python
ROLES = {"researcher": "Find facts relevant to the task. Output bullet points with sources.",
         "writer": "Write a clear draft using only the research notes.",
         "critic": "List concrete problems with the draft, or reply APPROVED."}
def agent(role, content): return llm(f"{ROLES[role]}\n\n{content}")
def collaborate(task, max_rounds=3):
    notes = agent("researcher", task)
    draft = agent("writer", f"Task: {task}\nNotes:\n{notes}")
    for _ in range(max_rounds):
        review = agent("critic", f"Task: {task}\nDraft:\n{draft}")
        if "APPROVED" in review: break
        draft = agent("writer", f"Revise the draft.\nNotes:\n{notes}\nDraft:\n{draft}\nCritique:\n{review}")
    return draft
```

**23. Code causal scaled dot-product attention from scratch.**
See 16.2 (PyTorch). NumPy version:
```python
def attention_np(Q, K, V):                      # (T, d)
    T, d = Q.shape
    s = Q @ K.T / np.sqrt(d)
    s[np.triu(np.ones((T, T), bool), 1)] = -np.inf
    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    return w @ V
```

**24. Code multi-head attention, then convert it to grouped-query attention.**
Start from 16.3. GQA changes only the K/V projections and repeats K/V heads:
```python
class GQA(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads):
        super().__init__()
        self.h, self.kv, self.hd = n_heads, n_kv_heads, d // n_heads
        self.q = nn.Linear(d, n_heads * self.hd, bias=False)
        self.k = nn.Linear(d, n_kv_heads * self.hd, bias=False)    # fewer KV heads
        self.v = nn.Linear(d, n_kv_heads * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))
```
With `n_kv_heads == n_heads` it's MHA; with 1 it's MQA. The KV cache stores the un-repeated `k`, `v`.

**25. Code a KV cache with single-token decoding.**
```python
class CachedMHA(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h, self.hd = h, d // h
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
    def forward(self, x, cache=None):              # x: (B, T_new, d)
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, self.hd).transpose(1, 2) for t in self.qkv(x).split(C, -1))
        if cache is not None:                       # append new K/V to the cache
            k = torch.cat([cache[0], k], dim=2); v = torch.cat([cache[1], v], dim=2)
        # prefill (T>1) needs a causal mask; a single new token may attend to everything cached
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None and T > 1))
        return self.o(y.transpose(1, 2).reshape(B, T, C)), (k, v)
# prefill: out, cache = attn(prompt_embeds)          decode: out, cache = attn(new_token_embed, cache)
```

**26. Code BPE encoding with learned merges.**
Training is in 16.8. Encoding applies merges in learned order:
```python
def bpe_encode(word, merges):
    ranks = {pair: i for i, pair in enumerate(merges)}
    symbols = list(word) + ["</w>"]
    while True:
        pairs = [(ranks.get((a, b), float("inf")), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
        if not pairs: break
        rank, i = min(pairs)
        if rank == float("inf"): break
        symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
    return symbols
```

**27. Code temperature, top-k and top-p sampling.**
See 16.6.

**28. Code an LRU cache with O(1) operations and per-entry expiry.**
```python
from collections import OrderedDict
import time
class LRUCacheTTL:
    def __init__(self, capacity):
        self.cap, self.d = capacity, OrderedDict()          # key -> (value, expires_at)
    def get(self, key):
        if key not in self.d: return None
        value, exp = self.d[key]
        if exp is not None and time.monotonic() > exp:
            del self.d[key]; return None
        self.d.move_to_end(key); return value
    def put(self, key, value, ttl=None):
        if key in self.d: self.d.move_to_end(key)
        self.d[key] = (value, time.monotonic() + ttl if ttl else None)
        if len(self.d) > self.cap: self.d.popitem(last=False)   # evict least recently used
```
`OrderedDict` gives O(1) moves and pops (a hash map plus doubly linked list underneath). Expired entries are removed lazily on access.

**29. Code a token-bucket limiter where cost depends on tokens, then make it work across servers.**
```python
class TokenBucket:
    def __init__(self, capacity, refill_per_sec):
        self.cap, self.rate = capacity, refill_per_sec
        self.tokens, self.last = capacity, time.monotonic()
    def allow(self, cost):                       # cost = estimated input + max output tokens
        now = time.monotonic()
        self.tokens = min(self.cap, self.tokens + (now - self.last) * self.rate); self.last = now
        if self.tokens >= cost:
            self.tokens -= cost; return True
        return False
```
Distributed: keep `tokens` and `last` per key in Redis and update them atomically with a Lua script (read, refill, check, decrement in one step) so concurrent servers share one bucket; reconcile with actual token usage after the response (refund or charge the difference).

**30. Code an async job that runs an LLM over 50,000 documents with a concurrency limit, retries and isolated failures.**
```python
import asyncio, random
async def process_all(docs, call, concurrency=32, max_tries=5):
    sem = asyncio.Semaphore(concurrency)
    results, errors = {}, {}
    async def one(doc_id, text):
        async with sem:
            for attempt in range(max_tries):
                try:
                    results[doc_id] = await call(text); return
                except RetryableError:
                    await asyncio.sleep(random.uniform(0, min(30, 0.5 * 2 ** attempt)))
                except Exception as e:              # non-retryable: isolate, don't crash the batch
                    errors[doc_id] = repr(e); return
            errors[doc_id] = "max retries exceeded"
    await asyncio.gather(*(one(i, t) for i, t in docs.items()))
    return results, errors
```
For 50k items, also checkpoint results to disk periodically, process in chunks rather than creating all tasks at once if memory matters, and consider the provider's batch API (cheaper, no rate-limit juggling).

**31. Code an SSE parser that copes with events split across network chunks.**
```python
class SSEParser:
    def __init__(self): self.buf = ""
    def feed(self, chunk: str):
        """Yield complete events; keep partial data buffered across chunks."""
        self.buf += chunk.replace("\r\n", "\n")
        while "\n\n" in self.buf:
            raw, self.buf = self.buf.split("\n\n", 1)
            event, data = "message", []
            for line in raw.split("\n"):
                if line.startswith(":"): continue                 # comment / keep-alive
                field, _, value = line.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if field == "event": event = value
                elif field == "data": data.append(value)
            if data:
                payload = "\n".join(data)
                if payload == "[DONE]": return
                yield event, json.loads(payload)
```
Feed it decoded text (use an incremental UTF-8 decoder, since a chunk boundary can split a multi-byte character).

**32. Code a minimal agent loop with tool dispatch, error handling and a step limit.**
See 16.13; combine it with the `ToolRegistry` from Q12 above, and add a token/cost budget check each iteration.

## 20.14 Judgment and Behavioral


For these, interviewers look for judgment: clear reasoning, trade-offs, measurement, and honest communication. Use STAR (Situation, Task, Action, Result) for "tell me about a time" questions and quantify results. (→ 19.1)

**1. How would you describe AI engineering, and how is it different from ML engineering?**
AI engineering builds products on top of foundation models: prompting, RAG, agents, tool integration, evaluation, guardrails, cost and latency optimization, and LLMOps. ML engineering traditionally centers on training and deploying your own models: data pipelines, feature engineering, training, model serving, and monitoring numeric metrics. The skills overlap, but AI engineering starts from a capable pretrained model and focuses on adaptation, evaluation of open-ended outputs, and system design around a probabilistic component.

**2. How do you tell whether a problem needs AI at all?**
Use traditional software when rules are clear, outputs must be exact and deterministic, and errors are costly (tax calculations, access control). Use AI when inputs are unstructured or varied (language, images), rules are too many or fuzzy to write, and some error is tolerable or reviewable. Also check: is there data to evaluate it, what does a mistake cost, can a simpler heuristic get 80% of the value, and does the ROI justify ongoing model costs? Often the answer is hybrid: AI for understanding, code for decisions and enforcement.

**3. How do you show that an AI feature is worth its cost?**
Define the business metric it should move (time saved per task, tickets deflected, conversion, revenue, error reduction) and measure against a baseline with an A/B test or before/after comparison. Subtract total costs: model and infrastructure, engineering and maintenance, human review, and the cost of errors. Include adoption rate: an accurate feature nobody uses has no ROI. Report payback period and per-unit economics (cost per resolved ticket vs human cost).

**4. Hallucinations show up in production. Walk me through your response.**
Triage severity (a wrong fact in a chatbot vs wrong medical or financial information). Contain if serious (disable the feature, add a guardrail, roll back). Reproduce from traces: was the right context retrieved, did the model ignore it, or was there no answer available? Fix at the root (retrieval, grounding instructions, abstention behavior, verification step), add the case to the regression set, and monitor hallucination metrics. Communicate transparently with affected users if needed.

**5. API model or self-hosted open model: how do you decide?**
Compare: quality on your eval set (is an open model good enough?), data sensitivity and residency requirements, volume and traffic shape (high steady volume favors self-hosting), latency needs, customization (fine-tuning, full control over versions), team capacity to run GPU infrastructure, and total cost of ownership. A common path: start with APIs for speed, then move high-volume or sensitive workloads to self-hosted models once requirements are clear.

**6. How do you keep stakeholder expectations realistic on AI projects?**
Set expectations early that AI is probabilistic: agree on what "good enough" means with measurable acceptance criteria and an eval set; show prototypes on real data quickly, including failure cases; communicate in terms of rates ("correct on 92% of test questions, abstains on 5%"); plan for human review where errors are costly; deliver iteratively with regular demos; and be explicit about risks, costs and timelines for improving quality.

**7. A RAG system performs poorly. How do you debug it?**
Build or use an eval set, then debug stage by stage on failing questions: (1) Is the answer in the corpus? (2) Was it parsed correctly? (3) Is it in a sensible chunk? (4) Was it retrieved, and at what rank? (5) Did it survive reranking and make it into the prompt? (6) Did the model use it correctly? Categorize failures, fix the biggest category first (often parsing or retrieval), and re-measure after each change. (→ 9.8)

**8. How do you keep up with a field that changes this fast?**
Give concrete habits: follow key papers (arXiv, Hugging Face daily papers), lab and engineering blogs, a few trusted newsletters and practitioners; read technical reports of major model releases; try new models and tools hands-on on your own eval set; contribute to or read open-source code (vLLM, inference engines, agent frameworks); and filter hype by asking whether something improves your metrics.

**9. How do you balance experimentation with reliability?**
Separate exploration from production: prototype quickly in sandboxes, but promote to production only through eval gates, staged rollouts (shadow, canary, A/B), feature flags and rollback plans. Keep a stable, well-tested core path with fallbacks, and run experiments at the edges. Track both innovation metrics (quality gains) and reliability metrics (SLOs, incident rate).

**10. Tell me about a difficult AI project and what you learned.**
Structure: *Problem* (business context and why it was hard); *Approach* (options you considered and why you chose one: e.g. RAG vs fine-tuning, model choice, eval design); *Trade-offs* (quality vs latency vs cost, build vs buy, what you deliberately didn't do); *Outcome* (quantified results: accuracy, latency, cost, adoption) and *Lessons* (what you'd do differently). Prepare a version with a technical deep dive ready, since interviewers will drill into one component.

**11. Your model produces biased or harmful outputs in production. What do you do?**
Act fast to contain: disable or restrict the affected path, add a guardrail, or roll back. Assess scope through logs (how many users, which cases). Find the root cause (data, prompt, model update, retrieval content). Fix and validate with targeted tests and fairness metrics; involve legal, policy and comms where needed; communicate with affected users; run a blameless post-mortem; and add monitoring so it's caught earlier next time.

**12. An AI system is over budget. How do you bring costs down?**
Attribute costs by feature, call type and user segment to find the biggest contributors. Then apply levers in order of effort: prompt trimming and caching, output caps, removing redundant calls, model routing to cheaper models, response caching, batch APIs, and eventually fine-tuning a smaller model for high-volume tasks. Verify each change against the eval set, and set budgets and alerts so it doesn't creep back.

**13. Tell me about a time you traded accuracy for latency.**
Frame: the user experience requirement (e.g. autocomplete needs < 300 ms; a report can take a minute), the measured quality–latency curve of options, and the decision. Good answers show options beyond a binary choice: a fast model for the first response plus a slower model in the background, routing by difficulty, streaming to cut perceived latency, speculative decoding, or caching. Quantify the result.

**14. Quality is slowly getting worse in production. How do you handle it?**
Detect it with continuous evaluation and monitoring (sampled judge scores, user feedback, task success). Diagnose: input drift (new topics, languages, user types), stale knowledge base, a silent model version change by the provider, upstream data or parsing changes, or prompt changes. Fix accordingly (update index, re-tune prompts, pin versions, retrain), add the new cases to evals, and set alerts on leading indicators.

**15. How do you explain AI limitations to non-technical people?**
Use analogies and concrete examples: "It's like a very fast, well-read new employee who sometimes confidently misremembers." Show real failure examples alongside successes; express quality as rates on realistic tests; explain what mitigations exist (citations, human review) and what residual risk remains; and tie limitations to business impact and decisions they need to make.

**16. How would you build an AI feature with very little labeled data?**
Start with a strong foundation model and prompting (zero/few-shot), since it needs little data. Create a small, high-quality eval set with experts; use LLMs to generate synthetic examples and draft labels that humans review; use active learning to label the most informative cases; collect feedback from early users as labels; and only fine-tune once you have enough quality data and a clear gap.

**17. How have you worked with cross-functional partners on AI projects?**
Show how you worked with product (defining success metrics and scope), design (UX for uncertainty, feedback, human-in-the-loop), domain experts (eval sets, rubrics), legal and security (privacy, compliance), and infrastructure (deployment, cost). Give an example where you translated technical constraints into product decisions or resolved a disagreement with data.

**18. Where do you think AI engineering is heading in the next few years?**
Reasonable themes: more capable agents doing longer autonomous tasks, with harness design, evaluation and reliability engineering becoming central; standard protocols (MCP, A2A) for tools and agent interoperability; cheaper inference pushing AI into more products and on-device; evaluation and observability maturing into a discipline; more regulation and governance work; and engineers spending more time specifying, verifying and supervising AI work than writing every line. Show a balanced view with uncertainty, not hype.

**19. Why do you want this role?**
Connect three things: what excites you about the work (specific problems the team solves), what you bring (relevant experience, projects, domain expertise), and what you want to grow into. Reference the company's product, recent releases or engineering blog to show research. Avoid generic answers about AI being "the future."

**20. A PM wants to launch with a 15% hallucination rate on edge cases. How do you raise the risk?**
Quantify impact, not just the rate: how often edge cases occur in real traffic, what a hallucination costs in this context (user trust, legal, safety), and examples of actual failures. Offer options: mitigations (abstention, citations, guardrails, human review for those cases), narrowing scope to exclude edge cases, a limited beta with monitoring, or a delay with a plan to reduce the rate. Recommend one with clear criteria, and agree on monitoring and a rollback trigger. The goal is an informed decision, not a veto.

**21. An executive asks why the AI can't be 100% accurate. What do you say?**
Explain that LLMs generate the most likely answer based on patterns learned from data rather than looking up verified facts, so they can produce confident but wrong answers, especially on rare or ambiguous cases, and that language tasks often have no single correct answer. Compare to human experts, who also make errors. Then focus on what you control: how accuracy is measured, current rate, how you reduce errors (grounding in company data, verification, human review on high-stakes cases), and how residual risk is managed.

**22. A complex agent scores 15% higher on benchmarks than a simpler RAG pipeline that's easier to run. Which do you ship?**
Ask: does the 15% hold on *our* eval set and translate into user or business value? What are the costs: latency, per-request cost, failure modes, debugging and on-call burden, team expertise, and reliability variance (agents are less predictable)? Options: ship the simple RAG pipeline first and add agentic behavior only for the query types where it clearly wins (routing), or run an A/B test. Default to simplicity unless the gain is significant where it matters and the team can operate the complexity.