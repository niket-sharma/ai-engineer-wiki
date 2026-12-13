---
title: "Part 17 — Formula & Numbers Cheat Sheet"
aliases: []
tags: [guide, cheatsheet, formulas]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 17 — Formula & Numbers Cheat Sheet

> **⏱ ~2 min read** · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-17-1"></a>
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

<a id="sec-17-2"></a>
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

<a id="sec-17-3"></a>
## 17.3 Precision formats

FP32 (1/8/23) · BF16 (1/8/7) · FP16 (1/5/10) · FP8 E4M3 (1/4/3) · FP8 E5M2 (1/5/2) · INT8 · INT4 / NF4

<a id="sec-17-4"></a>
## 17.4 Parallelism one-liners

- **DP**: copy model, split batch, all-reduce grads.
- **ZeRO-1/2/3**: shard optimizer → + grads → + params.
- **TP**: split matrices inside layers (needs NVLink).
- **PP**: split layers into stages (bubbles; micro-batches).
- **CP/SP**: split the sequence (ring attention).
- **EP**: split MoE experts (all-to-all).

---

[← Part 16](guide-16-coding-drills.md) · [Guide Hub](index.md) · [Part 18 →](guide-18-rapid-fire-qa.md)
