---
title: "Part 7 — Inference, Decoding & Serving"
aliases: []
tags: [guide, inference, serving, quantization]
related: ["[[continuous-batching]]", "[[cost-optimization]]", "[[kv-cache]]", "[[model-routing]]", "[[paged-attention]]", "[[quantization]]", "[[speculative-decoding]]", "[[structured-output]]", "[[tensor-parallelism]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 7 — Inference, Decoding & Serving

> **⏱ ~5 min read** · **Practice:** [Serving Hardware and Scale (36 Qs)](practice/practice-04-inference-serving.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-7-1"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[structured-output]]
<!-- crosslink:end -->

<a id="sec-7-2"></a>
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

<a id="sec-7-3"></a>
## 7.3 KV cache

$$\text{KV bytes} = 2 \times L \times n_{kv} \times d_{head} \times \text{seq\_len} \times \text{batch} \times \text{bytes per element}$$

**Example (LLaMA-2-7B, MHA, FP16):** $2\times32\times32\times128\times2 = 524{,}288$ bytes ≈ **0.5 MB per token**. A 4k context = 2 GB per sequence. At batch 32 → 64 GB, more than the weights. This is why GQA, MLA, KV quantization, and paging matter.

**Reducing KV cache:** GQA/MQA/MLA, KV quantization (FP8/INT4), sliding windows, token eviction (H2O, StreamingLLM attention sinks), prefix sharing.

<!-- crosslink:start -->
**Deep dives:** [[kv-cache]]
<!-- crosslink:end -->

<a id="sec-7-4"></a>
## 7.4 Serving optimizations

- **Continuous (in-flight) batching**: schedule at the iteration level; finished sequences leave and new ones join every step instead of waiting for the whole batch. Big throughput gains (Orca, vLLM, TGI, TensorRT-LLM, SGLang).
- **PagedAttention (vLLM)**: store KV in fixed-size blocks with a block table, like OS virtual memory. Removes fragmentation (from ~60–80% waste to <4%) and enables copy-on-write sharing for beam search / parallel sampling.
- **Prefix caching / RadixAttention (SGLang)**: reuse KV for shared prompt prefixes (system prompts, few-shot examples, multi-turn history). Basis of API "prompt caching" discounts.
- **Chunked prefill**: split long prefills into chunks interleaved with decode steps to keep ITL smooth.
- **Disaggregated prefill/decode**: run prefill and decode on separate GPU pools, transfer KV; each tuned for its bottleneck (DistServe, Splitwise).
- **Speculative decoding**: a cheap draft (small model, n-gram lookup, Medusa heads, EAGLE) proposes $k$ tokens; the target model verifies all $k$ in one forward pass. Accept token with probability $\min(1, p_{target}/q_{draft})$, resample from the adjusted residual on rejection. **The output distribution is exactly the target's**, and speedup is typically 2–3× when acceptance is high.
- **Kernel fusion & CUDA graphs**: fewer launches and memory round-trips.
- **Tensor parallelism** for latency (split each layer across GPUs); **pipeline parallelism** mainly for capacity.

<!-- crosslink:start -->
**Deep dives:** [[continuous-batching]] · [[paged-attention]] · [[speculative-decoding]] · [[tensor-parallelism]]
<!-- crosslink:end -->

<a id="sec-7-5"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[quantization]]
<!-- crosslink:end -->

<a id="sec-7-6"></a>
## 7.6 Choosing hardware & deployment

- Memory capacity decides *whether it fits*; memory bandwidth decides *decode speed*; FLOPs decide *prefill speed*.
- Rough fit check: weights + KV cache (batch × context) + ~10–20% overhead.
- Options: managed APIs (fastest to ship), dedicated endpoints, self-hosted (vLLM / SGLang / TensorRT-LLM / TGI), edge (llama.cpp, MLX, ONNX Runtime).
- **Build vs buy**: data residency, cost at volume, latency SLOs, customization, ops burden.

<a id="sec-7-7"></a>
## 7.7 Cost levers (in order of usual impact)

1. Pick the smallest model that meets quality (route easy queries to small models, hard ones to big).
2. Shorten prompts; cache prefixes; cap output length.
3. Batch offline work (batch APIs are often ~50% cheaper).
4. Semantic/response caching for repeated questions.
5. Quantize and use efficient serving for self-hosted.
6. Distill a fine-tuned small model for high-volume narrow tasks.

<!-- crosslink:start -->
**Deep dives:** [[cost-optimization]] · [[model-routing]]
<!-- crosslink:end -->

<a id="sec-7-8"></a>
## 7.8 Interview angles

- *Why is decoding memory-bound?* → each step does a matrix-vector product per layer; arithmetic intensity ≈ 1–2 FLOPs/byte at batch 1, far below the GPU's ridge point.
- *How does speculative decoding keep quality?* → rejection sampling makes the accepted distribution identical to the target's.
- *Your p99 latency spiked after launch. What do you check?* → long prompts hogging prefill (chunked prefill), KV cache preemption/swapping, batch size, queueing, output length distribution, cold starts, GPU memory pressure.
- *How would you serve 100 fine-tuned variants cheaply?* → one base model + multi-LoRA serving with adapter batching.

---

[← Part 6](guide-06-peft.md) · [Guide Hub](index.md) · [Part 8 →](guide-08-prompt-context-engineering.md)
