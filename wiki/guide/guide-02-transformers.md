---
title: "Part 2 — Transformers in Depth"
aliases: []
tags: [guide, transformers, architecture]
related: ["[[attention-mechanism]]", "[[flash-attention]]", "[[positional-encoding]]", "[[transformer-architecture]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 2 — Transformers in Depth

> **⏱ ~5 min read** · **Practice:** [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-2-1"></a>
## 2.1 Scaled dot-product attention

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

- $Q = XW_Q,\ K = XW_K,\ V = XW_V$. $M$ is the mask ($-\infty$ above the diagonal for causal attention).
- **Why divide by $\sqrt{d_k}$?** If $q,k$ have unit-variance components, $q\cdot k$ has variance $d_k$. Large logits saturate softmax, giving near-one-hot outputs and vanishing gradients. Scaling restores unit variance.
- **Intuition:** each token forms a query, scores every key, and takes a weighted average of values. It is a differentiable, content-based lookup.
- **Complexity:** $O(n^2 d)$ time and $O(n^2)$ memory for the score matrix (sequence length $n$). This quadratic term is the root of the long-context problem.

<!-- crosslink:start -->
**Deep dives:** [[attention-mechanism]]
<!-- crosslink:end -->

<a id="sec-2-2"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[attention-mechanism]]
<!-- crosslink:end -->

<a id="sec-2-3"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[transformer-architecture]]
<!-- crosslink:end -->

<a id="sec-2-4"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[positional-encoding]]
<!-- crosslink:end -->

<a id="sec-2-5"></a>
## 2.5 Architectural families

| Family | Attention | Objective | Examples | Best for |
|---|---|---|---|---|
| Encoder-only | Bidirectional | Masked LM | BERT, RoBERTa, DeBERTa | Classification, embeddings, NER |
| Decoder-only | Causal | Next-token | GPT, LLaMA, Claude, Mistral | Generation, general-purpose LLMs |
| Encoder–decoder | Bi + cross-attn | Span corruption / seq2seq | T5, BART | Translation, summarization |

**Why decoder-only won:** one simple objective using every token, scales cleanly, KV cache makes generation efficient, in-context learning emerges, and instruction tuning covers tasks that once needed encoders.

<!-- crosslink:start -->
**Deep dives:** [[transformer-architecture]]
<!-- crosslink:end -->

<a id="sec-2-6"></a>
## 2.6 Mixture of Experts (MoE)

- Replace the dense MLP with $E$ expert MLPs plus a router. Each token goes to the **top-k** experts (k = 1 or 2, or more fine-grained experts in newer designs).
- **Total vs active parameters**: e.g. Mixtral 8×7B has ~47B total but ~13B active per token. Compute scales with active parameters; memory scales with total.
- **Challenges:** load imbalance (fix with auxiliary load-balancing loss or bias-based balancing), capacity factor and token dropping, all-to-all communication under expert parallelism, training instability (router z-loss helps).
- **Shared experts** (DeepSeek-MoE) always-on experts that capture common knowledge.

<!-- crosslink:start -->
**Deep dives:** [[transformer-architecture]]
<!-- crosslink:end -->

<a id="sec-2-7"></a>
## 2.7 Efficient attention and long context

- **FlashAttention**: exact attention, IO-aware. Tiles Q/K/V into SRAM, uses an *online softmax* (running max and sum) so the $n\times n$ matrix never lives in HBM. Memory falls from $O(n^2)$ to $O(n)$; large speedups because attention is memory-bandwidth bound. FA-2 improves parallelism; FA-3 targets Hopper (async, FP8).
- **Sliding-window attention** (Mistral): each token attends to the last $w$ tokens; receptive field grows with depth.
- **Sparse / linear attention** (Longformer, BigBird, Performer, linear transformers): lower complexity, usually some quality loss.
- **State-space models** (S4, Mamba) and hybrids (Jamba): linear-time recurrence with constant inference state. Weaker at exact recall/copying; hybrids interleave attention layers.
- **Ring attention / context parallelism**: shard the sequence across devices, pass K/V blocks around a ring.
- **"Lost in the middle"**: models retrieve facts at the start and end of long contexts better than the middle. Test with needle-in-a-haystack and RULER-style evaluations.

<!-- crosslink:start -->
**Deep dives:** [[flash-attention]]
<!-- crosslink:end -->

<a id="sec-2-8"></a>
## 2.8 Interview angles

- *Why is attention quadratic, and what can you do about it?* → score matrix; FlashAttention (memory, not FLOPs), sparse/linear/SSM (FLOPs), retrieval (avoid long context).
- *Why does the KV cache exist?* → in causal decoding, past K/V never change, so cache them; each new token only computes its own Q/K/V.
- *Where do most parameters and FLOPs live?* → MLP ≈ 2/3 of layer params; at long context the attention $n^2$ term starts to dominate FLOPs.
- *What does an induction head do?* → copies patterns: if "A B … A" then predict "B". Believed to underlie in-context learning.

---

[← Part 1](guide-01-ml-foundations.md) · [Guide Hub](index.md) · [Part 3 →](guide-03-tokenization-embeddings.md)
