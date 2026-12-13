---
title: "Part 1 — ML & Deep Learning Foundations"
aliases: []
tags: [guide, fundamentals, classic-ml]
related: ["[[learning-rate-schedules]]", "[[optimizers]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 1 — ML & Deep Learning Foundations

> **⏱ ~3 min read** · **Practice:** [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-1-1"></a>
## 1.1 Learning theory essentials

- **Bias–variance trade-off.** Expected error = bias² + variance + irreducible noise. Large neural nets break the classic U-curve: you see *double descent*, where test error falls again once models are past the interpolation threshold.
- **Generalization levers:** more data, regularization (weight decay, dropout, early stopping), data augmentation, smaller learning rate at the end of training, ensembling.
- **Train / validation / test discipline.** Never tune on test. For LLMs, also watch for *benchmark contamination* (test data leaked into pretraining corpora).

<a id="sec-1-2"></a>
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

<a id="sec-1-3"></a>
## 1.3 Optimization

- **SGD with momentum**: $v \leftarrow \mu v + g$, $\theta \leftarrow \theta - \eta v$.
- **Adam**: keeps first moment $m$ (mean of gradients) and second moment $v$ (uncentered variance), with bias correction. Update $\theta \leftarrow \theta - \eta \, \hat m / (\sqrt{\hat v} + \epsilon)$.
- **AdamW**: decouples weight decay from the gradient update ($\theta \leftarrow \theta - \eta\lambda\theta$ applied separately). This is the default for transformers.
- **LR schedule for LLMs**: linear warmup (stabilizes early training when Adam's second-moment estimates are poor) followed by cosine decay or warmup-stable-decay (WSD).
- **Gradient clipping** by global norm (typically 1.0) prevents loss spikes.
- **Memory cost of Adam**: two extra fp32 states per parameter (8 bytes/param). This is why optimizer sharding (ZeRO) matters.

<!-- crosslink:start -->
**Deep dives:** [[learning-rate-schedules]] · [[optimizers]]
<!-- crosslink:end -->

<a id="sec-1-4"></a>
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

<a id="sec-1-5"></a>
## 1.5 Classic NLP lineage (useful for "why transformers?")

1. Bag-of-words / TF-IDF → no word order.
2. word2vec / GloVe → static embeddings; "bank" has one vector.
3. RNN / LSTM / GRU → sequential, hard to parallelize, vanishing gradients over long ranges.
4. Seq2seq + attention (Bahdanau) → decoder looks back at all encoder states.
5. Transformer (2017) → attention only, fully parallel training, scales.
6. Pretrain-then-fine-tune: BERT (encoder, masked LM), GPT (decoder, causal LM), T5 (encoder–decoder, span corruption).

---

[← Guide Hub](index.md) · [Guide Hub](index.md) · [Part 2 →](guide-02-transformers.md)
