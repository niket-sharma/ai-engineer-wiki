---
title: "Part 6 — Parameter-Efficient Fine-Tuning (PEFT)"
aliases: []
tags: [guide, peft, fine-tuning, lora]
related: ["[[lora-qlora]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 6 — Parameter-Efficient Fine-Tuning (PEFT)

> **⏱ ~3 min read** · **Practice:** [Fine-Tuning and Alignment (33 Qs)](practice/practice-03-fine-tuning-alignment.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-6-1"></a>
## 6.1 When to fine-tune at all

Use this decision ladder:

1. **Prompting** (zero/few-shot, better instructions) → cheapest, try first.
2. **RAG** → when the gap is *knowledge* (private, fresh, or citable facts).
3. **Fine-tuning** → when the gap is *behavior*: format, style, tone, domain jargon, a narrow task at lower latency/cost, or distilling a big model into a small one.
4. **Continued pretraining** → large domain corpus with a new vocabulary (e.g. chemistry, legal), before SFT.

Fine-tuning is a poor way to inject facts: it is unreliable, hard to update, and can increase hallucination on unseen facts.

<a id="sec-6-2"></a>
## 6.2 LoRA

Freeze $W_0 \in \mathbb{R}^{d\times k}$ and learn a low-rank update:
$$W = W_0 + \frac{\alpha}{r} BA,\quad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r \ll \min(d,k)$$

- $A$ is initialized randomly, $B$ to zero, so training starts exactly at the base model.
- Trainable params per matrix: $r(d+k)$ vs $dk$. For $d=k=4096$, $r=16$: 131k vs 16.8M (0.8%).
- **No inference latency**: merge $BA$ into $W_0$ after training. Or keep adapters separate and hot-swap many per base model (multi-LoRA serving, e.g. S-LoRA, vLLM).
- **Where to apply**: originally $W_Q, W_V$; now usually all linear layers (attention + MLP) for best quality.
- **Hyperparameters**: $r$ = 8–64, $\alpha$ = $r$ or $2r$, LR ~1e-4 to 2e-4 (higher than full fine-tuning).
- **Variants**: DoRA (decompose into magnitude and direction), rsLoRA (scale by $\alpha/\sqrt r$), LoRA+ (different LRs for A and B), VeRA.

<!-- crosslink:start -->
**Deep dives:** [[lora-qlora]]
<!-- crosslink:end -->

<a id="sec-6-3"></a>
## 6.3 QLoRA

- Base model quantized to **4-bit NF4** (NormalFloat, information-theoretically optimal for normally distributed weights), LoRA adapters in BF16.
- **Double quantization** (quantize the quantization constants) and **paged optimizers** (handle memory spikes via unified memory).
- Fine-tune a 65–70B model on a single 48–80 GB GPU.

<!-- crosslink:start -->
**Deep dives:** [[lora-qlora]]
<!-- crosslink:end -->

<a id="sec-6-4"></a>
## 6.4 Other PEFT methods

| Method | Idea |
|---|---|
| Adapters (Houlsby) | Small bottleneck MLPs inserted in each layer; adds latency |
| Prefix tuning | Learn continuous key/value vectors prepended at every layer |
| Prompt tuning | Learn soft prompt embeddings at the input only |
| (IA)³ | Learn vectors that rescale activations |
| BitFit | Train only biases |

<a id="sec-6-5"></a>
## 6.5 Catastrophic forgetting

Fine-tuning can erase general abilities. Mitigations: LoRA (implicitly regularizes, "learns less, forgets less"), mixing in general/replay data, lower LR, fewer epochs, model merging, evaluating on general benchmarks after every run.

<a id="sec-6-6"></a>
## 6.6 Model merging

Combine fine-tuned models without training: linear weight averaging ("model soups"), task arithmetic (add task vectors $\theta_{ft} - \theta_{base}$), TIES and DARE (resolve sign conflicts / drop redundant deltas), SLERP.

<a id="sec-6-7"></a>
## 6.7 Practical fine-tuning checklist

- Start from the right base (instruct vs base) and match its **chat template exactly**.
- Clean, deduplicated, diverse data; hold out an eval set that mirrors production.
- Mask prompt tokens; pack sequences for efficiency (with attention masks that prevent cross-sample attention).
- Track train/eval loss, but judge by **task metrics and side-by-side review**, not loss.
- Watch for overfitting (eval loss rising, repetitive outputs); 1–3 epochs is typical.

---

[← Part 5](guide-05-post-training.md) · [Guide Hub](index.md) · [Part 7 →](guide-07-inference-serving.md)
