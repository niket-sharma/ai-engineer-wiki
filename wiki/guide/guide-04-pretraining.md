---
title: "Part 4 — Pretraining at Scale"
aliases: []
tags: [guide, pretraining, distributed-training]
related: ["[[distributed-training]]", "[[gradient-checkpointing]]", "[[learning-rate-schedules]]", "[[mixed-precision-training]]", "[[tensor-parallelism]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 4 — Pretraining at Scale

> **⏱ ~4 min read** · **Practice:** [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) · [Serving Hardware and Scale (36 Qs)](practice/practice-04-inference-serving.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-4-1"></a>
## 4.1 The objective

Causal LM: maximize $\sum_t \log p_\theta(x_t \mid x_{<t})$. Every token is a training signal, which makes it extremely data-efficient per example.

<a id="sec-4-2"></a>
## 4.2 Data pipeline

1. **Sources**: web crawl (Common Crawl), code, books, papers, math, multilingual, curated high-quality sets, increasingly synthetic data.
2. **Extraction**: HTML → text (boilerplate removal).
3. **Language ID** and **quality filtering**: heuristics (length, symbol ratio, repetition), perplexity filters against a reference model, model-based quality classifiers (e.g. FineWeb-Edu style "educational value" scorer).
4. **Deduplication**: exact (hashing) and near-duplicate (**MinHash + LSH** on n-gram shingles). Duplicates waste compute and increase memorization.
5. **Safety/PII filtering**: toxicity classifiers, PII scrubbing.
6. **Decontamination**: remove n-gram overlaps with eval benchmarks.
7. **Mixture design**: domain weights (e.g. upsample code and math); late-stage *annealing* on high-quality data at low LR boosts benchmarks.

<a id="sec-4-3"></a>
## 4.3 Scaling laws

- **Kaplan et al. (2020)**: loss falls as a power law in parameters $N$, data $D$, and compute $C$.
- **Chinchilla (Hoffmann et al., 2022)**: for a fixed compute budget, scale $N$ and $D$ roughly equally. **Compute-optimal ≈ 20 tokens per parameter.**
- **Training compute**: $C \approx 6ND$ FLOPs (2 for forward, 4 for backward).
- **In practice** models are trained far past Chinchilla-optimal (hundreds to thousands of tokens per parameter) because **inference cost** depends on $N$, so a smaller, over-trained model is cheaper to serve.
- **Emergent abilities** debate: some "emergence" is an artifact of discontinuous metrics (exact match); with continuous metrics many abilities improve smoothly.

### Worked example

7B model on 2T tokens: $6 \times 7\times10^9 \times 2\times10^{12} = 8.4\times10^{22}$ FLOPs. An H100 at ~400 TFLOP/s effective (≈40% MFU of ~1000 dense BF16) → $8.4\times10^{22}/4\times10^{14} \approx 2.1\times10^8$ GPU-seconds ≈ **58k GPU-hours** (~2.4 days on 1,024 GPUs).

**MFU (model FLOPs utilization)** = achieved model FLOPs / peak hardware FLOPs. 35–55% is good for large training runs.

<a id="sec-4-4"></a>
## 4.4 Numerics & mixed precision

| Format | Bits (sign/exp/mantissa) | Notes |
|---|---|---|
| FP32 | 1/8/23 | Master weights, optimizer states |
| FP16 | 1/5/10 | Narrow range → needs loss scaling |
| **BF16** | 1/8/7 | Same range as FP32, no loss scaling; default for training |
| FP8 E4M3 / E5M2 | 1/4/3, 1/5/2 | Hopper+; E4M3 for forward, E5M2 for gradients; needs per-tensor/block scaling |
| INT8 / INT4 | — | Mostly inference quantization |

**Training memory with mixed-precision Adam ≈ 16 bytes/param** (2 BF16 weights + 2 BF16 grads + 4 FP32 master + 4 Adam $m$ + 4 Adam $v$), **plus activations**. A 7B model → ~112 GB before activations, so it does not fit on one 80 GB GPU without sharding.

<!-- crosslink:start -->
**Deep dives:** [[mixed-precision-training]]
<!-- crosslink:end -->

<a id="sec-4-5"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[distributed-training]] · [[gradient-checkpointing]] · [[tensor-parallelism]]
<!-- crosslink:end -->

<a id="sec-4-6"></a>
## 4.6 Training stability

- **Loss spikes**: caused by bad data batches, LR too high, attention logit growth. Fixes: gradient clipping, lower LR, QK-norm, z-loss on logits, skipping bad batches, rolling back to a checkpoint.
- **Monitor**: loss, grad norm, LR, per-layer activation norms, throughput/MFU, eval loss on held-out domains.
- **Checkpointing and fault tolerance**: at thousands of GPUs, hardware failures happen daily; design for fast restart.

<!-- crosslink:start -->
**Deep dives:** [[learning-rate-schedules]]
<!-- crosslink:end -->

<a id="sec-4-7"></a>
## 4.7 Interview angles

- *Estimate how long it takes to train an N-param model on D tokens with G GPUs.* → $6ND / (G \times \text{peak} \times \text{MFU})$.
- *FSDP vs tensor parallel?* → FSDP shards storage and gathers whole layers (communication-heavy but simple); TP splits computation inside a layer (needs fast interconnect).
- *Why BF16 over FP16?* → dynamic range; no loss scaling.
- *Why over-train small models?* → total cost of ownership is dominated by inference.

---

[← Part 3](guide-03-tokenization-embeddings.md) · [Guide Hub](index.md) · [Part 5 →](guide-05-post-training.md)
