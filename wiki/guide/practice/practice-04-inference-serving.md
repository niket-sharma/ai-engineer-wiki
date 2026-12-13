---
title: "Practice 20.4 — Serving Hardware and Scale"
aliases: []
tags: [guide, practice, inference, serving]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.4 — Serving Hardware and Scale

> **🎯 36 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 4: Pretraining at Scale](../guide-04-pretraining.md) · [Part 7: Inference, Decoding & Serving](../guide-07-inference-serving.md)

<a id="q-1"></a>
**1. How do you make LLM inference faster in production?**

<details class="qa-answer">
<summary>Show answer</summary>

Measure TTFT vs per-token latency first. Then: efficient engines (vLLM, SGLang, TensorRT-LLM) with continuous batching and paged KV; quantization (FP8, INT4 weight-only) for memory-bound decode; speculative decoding; prefix caching; FlashAttention kernels; tensor parallelism for latency; smaller or distilled models; shorter prompts and outputs; chunked prefill; and hardware with higher memory bandwidth. (see [7.4](../guide-07-inference-serving.md#sec-7-4))

</details>

<a id="q-2"></a>
**2. Give an overview of LLM inference optimization techniques.**

<details class="qa-answer">
<summary>Show answer</summary>

*Model-level*: quantization, distillation, pruning, smaller models, MoE. *Attention and KV*: FlashAttention, GQA/MQA/MLA, KV quantization, paged KV, prefix caching, sliding windows. *Decoding*: speculative decoding (draft models, Medusa, EAGLE, n-gram), constrained decoding. *System*: continuous batching, chunked prefill, PD disaggregation, kernel fusion, CUDA graphs, parallelism. *Application*: routing, caching, prompt compression, output caps.

</details>

<a id="q-3"></a>
**3. How do you choose GPUs for serving LLMs?**

<details class="qa-answer">
<summary>Show answer</summary>

Memory capacity decides whether the model + KV cache fits (80–192 GB on H100/H200/B200/MI300X vs 24–48 GB on L4/L40S/A10). Memory bandwidth decides decode speed. FLOPs (and FP8/FP4 support) decide prefill and batch throughput. Interconnect (NVLink) matters for tensor parallelism. Then weigh cost per token at your latency SLO, availability, and software support (CUDA vs ROCm). Benchmark with your model and traffic.

</details>

<a id="q-4"></a>
**4. Why are GPUs good at deep learning?**

<details class="qa-answer">
<summary>Show answer</summary>

Thousands of simple cores grouped into streaming multiprocessors (SMs) run the same instruction over many data elements in parallel (SIMT). Tensor Cores perform small matrix multiply-accumulates in low precision (FP16/BF16/FP8) at very high throughput. A memory hierarchy (registers → shared memory/L1 SRAM per SM → L2 → HBM) shapes performance: high-bandwidth HBM feeds the cores, and performance depends on keeping data in fast on-chip memory. Deep learning is mostly matrix multiplication, which maps perfectly onto this.

</details>

<a id="q-5"></a>
**5. What is a CUDA kernel, and what makes one fast?**

<details class="qa-answer">
<summary>Show answer</summary>

A kernel is a function launched on the GPU across a grid of thread blocks; each block runs on an SM, and threads within a block share fast shared memory and synchronize. Threads compute their indices to process different data elements. Performance comes from coalesced memory access, data reuse in shared memory (tiling), high occupancy, and minimizing HBM round trips; fusing operations into one kernel (as FlashAttention does) avoids writing intermediates to HBM. Triton lets you write such kernels in Python.

</details>

<a id="q-6"></a>
**6. How does a TPU differ from a GPU?**

<details class="qa-answer">
<summary>Show answer</summary>

A custom accelerator built around large systolic arrays (the MXU) that stream data through a grid of multiply-accumulate units, performing matrix multiplications with minimal memory traffic, in BF16 and lower precision. Each chip has HBM; chips connect via high-speed inter-chip interconnect into pods (thousands of chips) for large-scale parallelism. Software goes through the XLA compiler (JAX, TensorFlow, PyTorch/XLA), which compiles whole graphs for the hardware.

</details>

<a id="q-7"></a>
**7. What is Groq's LPU, and why is it fast?**

<details class="qa-answer">
<summary>Show answer</summary>

Groq's Language Processing Unit is a deterministic, compiler-scheduled processor that keeps model weights in large on-chip SRAM instead of external HBM, so memory bandwidth per chip is extremely high and latency predictable. Because each chip has limited SRAM, a large model is spread across many chips connected in a pipeline. Result: very fast per-user token generation (low latency), at the cost of many chips per model and less flexibility.

</details>

<a id="q-8"></a>
**8. How much GPU memory does a 70B model need for serving? Will one 80 GB card do?**

<details class="qa-answer">
<summary>Show answer</summary>

Weights: FP16 140 GB, FP8/INT8 70 GB, INT4 ~35–40 GB. KV cache (Llama-3-70B: 80 layers, 8 KV heads, head dim 128, FP16): 2·80·8·128·2 B ≈ 0.33 MB/token, so 8 users × 8k tokens ≈ 21 GB. Activations and runtime overhead: a few GB. In FP16 it doesn't fit (needs 2+ GPUs with tensor parallelism). In FP8 it barely fits weights with ~5–8 GB left for KV, which is too little for real concurrency. In INT4 (~38 GB) it fits with ~35 GB of room for KV cache. Production usually uses 2–4 GPUs, or FP8 on 141 GB H200s.

</details>

<a id="q-9"></a>
**9. Using roofline reasoning, what is the best-case tokens/s for a 70B model on one H100 at batch size 1?**

<details class="qa-answer">
<summary>Show answer</summary>

At batch 1, every token requires reading all weights once, so tokens/s ≤ memory bandwidth / model bytes. H100 SXM ≈ 3.35 TB/s. FP16 (140 GB) doesn't fit on one GPU; across 2 GPUs with TP the bound is ~6.7/140 ≈ 48 tok/s. FP8 (70 GB) on one GPU: 3.35/70 ≈ **48 tok/s** upper bound. INT4 (~35 GB): ≈ 95 tok/s. Real systems reach ~60–80% of the bound because of KV reads, kernel overheads and communication. Compute isn't the limit: 2 × 70B = 140 GFLOPs per token is tiny next to ~1000 TFLOPs.

</details>

<a id="q-10"></a>
**10. Data parallelism vs model parallelism: what's the difference?**

<details class="qa-answer">
<summary>Show answer</summary>

Data parallelism: every GPU holds a full model copy, processes a different slice of the batch, and gradients are averaged (all-reduce). Model parallelism: the model itself is split across GPUs, either within layers (tensor parallelism) or by layers (pipeline parallelism), when it doesn't fit on one device. Large training combines both, along with sharding (ZeRO/FSDP). (see [4.5](../guide-04-pretraining.md#sec-4-5))

</details>

<a id="q-11"></a>
**11. How does tensor parallelism help with very large models?**

<details class="qa-answer">
<summary>Show answer</summary>

Splitting individual weight matrices across GPUs (Megatron style: column-split the first MLP matrix, row-split the second; split attention by heads), so each GPU computes part of each layer, followed by all-reduce. It lets models larger than one GPU's memory run, and cuts per-token latency because each GPU reads only its share of weights. Needs fast interconnect (NVLink), so it's usually kept within a node.

</details>

<a id="q-12"></a>
**12. How does pipeline parallelism work, and what are bubbles?**

<details class="qa-answer">
<summary>Show answer</summary>

Assigning consecutive groups of layers (stages) to different GPUs; activations pass from stage to stage. Micro-batching keeps all stages busy, but there are pipeline "bubbles" at the start and end of each batch (reduced by schedules like 1F1B and interleaving). Communication is point-to-point and light, so it works across nodes; for inference it increases capacity more than it reduces latency.

</details>

<a id="q-13"></a>
**13. What is mixed-precision training, and why use it?**

<details class="qa-answer">
<summary>Show answer</summary>

Doing most computation in 16-bit formats (BF16 or FP16), and FP8 on newer hardware, while keeping FP32 master weights and optimizer states for accurate updates. It roughly doubles throughput on Tensor Cores and halves activation memory. FP16 needs loss scaling to avoid gradient underflow; BF16 has FP32's exponent range and doesn't. (see [4.4](../guide-04-pretraining.md#sec-4-4))

</details>

<a id="q-14"></a>
**14. How does continuous batching raise throughput?**

<details class="qa-answer">
<summary>Show answer</summary>

Static batching waits until every sequence in a batch finishes, so short requests idle while long ones complete and new requests queue. Continuous (iteration-level) batching re-forms the batch at every decode step: finished sequences leave and waiting requests join immediately. GPUs stay full, throughput rises several-fold, and queueing latency drops.

</details>

<a id="q-15"></a>
**15. How does speculative decoding speed up generation without changing outputs?**

<details class="qa-answer">
<summary>Show answer</summary>

A cheap drafter proposes k next tokens; the large target model verifies all k in one parallel forward pass (cheap, because decode is memory-bound and verification reuses the same weight read). Tokens are accepted with probability min(1, p_target/p_draft), and on the first rejection a corrected token is sampled from the residual distribution. The output distribution is exactly the target's; speedups of 2–3× when the drafter's acceptance rate is high. (see [7.4](../guide-07-inference-serving.md#sec-7-4))

</details>

<a id="q-16"></a>
**16. How does Medusa do speculative decoding without a separate draft model?**

<details class="qa-answer">
<summary>Show answer</summary>

Instead of a separate draft model, Medusa adds several extra decoding heads on top of the target model's last hidden state; head i predicts the token i+1 positions ahead. Their top candidates form a tree of possible continuations, verified in one forward pass with tree attention, and the longest accepted prefix is kept. The heads are cheap to train (backbone frozen or jointly fine-tuned) and avoid managing a second model.

</details>

<a id="q-17"></a>
**17. How does EAGLE draft tokens at the feature level?**

<details class="qa-answer">
<summary>Show answer</summary>

EAGLE drafts at the feature level: a small autoregressive head takes the target model's second-to-top-layer features plus the embedding of the next token (shifted by one step) and predicts the next feature vector, which the target's frozen LM head turns into draft tokens. Feature-level prediction is more regular than token-level, so acceptance rates are high. EAGLE-2 builds dynamic draft trees based on confidence; EAGLE-3 fuses features from multiple layers and trains with on-policy drafting for further gains.

</details>

<a id="q-18"></a>
**18. What is n-gram (prompt lookup) speculation?**

<details class="qa-answer">
<summary>Show answer</summary>

Also called prompt lookup decoding: find the most recent n tokens of the output elsewhere in the context (the prompt or earlier output) and propose the tokens that followed them there as the draft, then verify with the target model as in speculative decoding. No draft model needed. Very effective when outputs copy from inputs: code editing, summarization with quotes, RAG answers, document rewriting.

</details>

<a id="q-19"></a>
**19. How do you manage KV cache memory in a serving system?**

<details class="qa-answer">
<summary>Show answer</summary>

The stored keys and values of past tokens used during decoding (see [7.3](../guide-07-inference-serving.md#sec-7-3)). Manage it with paged allocation (PagedAttention) to avoid fragmentation; admission control and preemption (swap or recompute) when memory runs out; prefix sharing; KV quantization; GQA/MLA models; limits on max context per request; sliding windows or eviction for very long sequences; and offloading cold blocks to CPU memory.

</details>

<a id="q-20"></a>
**20. Explain PagedAttention.**

<details class="qa-answer">
<summary>Show answer</summary>

vLLM's technique, inspired by OS virtual memory: the KV cache is split into fixed-size blocks (e.g. 16 tokens) stored non-contiguously, with a per-sequence block table mapping logical to physical blocks. Memory is allocated on demand, so there's almost no fragmentation or over-reservation (waste drops from ~60–80% to under 4%), batch sizes grow, and blocks can be shared copy-on-write across sequences with common prefixes or parallel samples.

</details>

<a id="q-21"></a>
**21. What is the GGUF format?**

<details class="qa-answer">
<summary>Show answer</summary>

llama.cpp's single-file model format: a header with key–value metadata (architecture, hyperparameters, tokenizer vocabulary, chat template) followed by tensor information and aligned tensor data, which can be memory-mapped for fast loading. It supports many quantization types, notably "k-quants" (e.g. Q4_K_M), which quantize weights in blocks with per-block scales and super-block scales, mixing precisions across tensors so sensitive layers keep more bits.

</details>

<a id="q-22"></a>
**22. How do you optimize LLMs for phones and edge devices?**

<details class="qa-answer">
<summary>Show answer</summary>

Small models (1–4B) or distilled task models; aggressive quantization (INT4, mixed precision); hardware-specific runtimes (Core ML, MLX, ExecuTorch, TFLite/LiteRT, ONNX Runtime, llama.cpp) using NPUs and GPUs; operator fusion; limited context length to bound KV memory; speculative decoding; memory mapping; caching; and hybrid cloud fallback for hard requests.

</details>

<a id="q-23"></a>
**23. How do FP16, BF16, INT8 and INT4 compare for quality and speed?**

<details class="qa-answer">
<summary>Show answer</summary>

Precision formats: FP16 and BF16 (16-bit floats; BF16 has a wider exponent range) are the baseline with negligible loss vs FP32. INT8/FP8 (8-bit) is near-lossless with good methods. INT4 is usually small loss with GPTQ/AWQ, more noticeable on reasoning, long context and small models. Below 4 bits, quality degrades quickly without QAT. Bigger models tolerate quantization better. (see [7.5](../guide-07-inference-serving.md#sec-7-5))

</details>

<a id="q-24"></a>
**24. How do you autoscale GPU inference?**

<details class="qa-answer">
<summary>Show answer</summary>

Scale on the right signals: queue depth, pending requests, KV cache utilization, tokens/s or latency SLO breaches, rather than CPU. Account for slow GPU node provisioning and model load times: keep warm pools, pre-pull images, cache weights on local NVMe, and scale predictively ahead of known peaks. Set min replicas for availability and max for cost; use Kubernetes with KEDA or custom controllers.

</details>

<a id="q-25"></a>
**25. How should load balancing work for LLM serving?**

<details class="qa-answer">
<summary>Show answer</summary>

Distributing requests across replicas to maximize throughput and meet latency SLOs. LLM-specific: balance by load signals (queue length, KV usage, in-flight tokens) rather than round-robin, since request costs vary hugely; prefix- or session-aware routing to reuse KV caches; routing to the right model or LoRA adapter; health checks and draining for failed or updating replicas.

</details>

<a id="q-26"></a>
**26. How do you serve several models with limited GPU memory?**

<details class="qa-answer">
<summary>Show answer</summary>

Options: dedicate GPUs per high-traffic model; co-locate small models on one GPU with memory limits (MIG partitioning on A100/H100, or MPS); multi-LoRA serving (one base model, many adapters); dynamic loading and unloading with LRU eviction for long-tail models (with cold-start cost); quantization to fit more; and capacity planning per model based on traffic.

</details>

<a id="q-27"></a>
**27. What is model sharding, and when do you need it?**

<details class="qa-answer">
<summary>Show answer</summary>

Splitting a model's parameters across multiple devices (tensor, pipeline or expert parallelism for inference; ZeRO/FSDP sharding for training). Use it when weights plus KV cache exceed one GPU's memory, or to reduce latency by spreading the per-token weight reads across more memory bandwidth.

</details>

<a id="q-28"></a>
**28. How do you queue and prioritize requests in an AI service?**

<details class="qa-answer">
<summary>Show answer</summary>

Put requests into queues by priority class (interactive vs batch, paid tiers); the scheduler admits work based on available KV memory and SLOs, favoring high priority while preventing starvation (aging, weighted fair queuing per tenant); allow preemption of low-priority sequences; set per-tenant concurrency limits; and shed load or return 429 with retry hints when queues exceed limits.

</details>

<a id="q-29"></a>
**29. Self-hosting vs API: how do the costs compare?**

<details class="qa-answer">
<summary>Show answer</summary>

APIs: no upfront cost or ops, pay per token, frontier models, elastic scaling; expensive at high steady volume and less control over data and versions. Self-hosted: GPU costs (often $2–4+/hour per H100 equivalent) whether busy or idle plus engineering and ops effort; cheaper per token at high, steady utilization, full data control, customization. Break-even depends on utilization: low or spiky traffic favors APIs; high steady traffic with open models good enough favors self-hosting.

</details>

<a id="q-30"></a>
**30. How do you reduce cold-start latency for serverless model deployments?**

<details class="qa-answer">
<summary>Show answer</summary>

Keep a minimum of warm instances; cache model weights on fast local storage or use pre-baked images; use fast-loading formats (safetensors, memory mapping) and parallel loading; snapshot and restore GPU state where supported; use smaller or quantized models; predictively scale before demand; and route to always-on capacity for latency-critical paths.

</details>

<a id="q-31"></a>
**31. Where can caching remove redundant computation in inference?**

<details class="qa-answer">
<summary>Show answer</summary>

Prefix/KV caching across requests sharing prompt prefixes (system prompts, documents, conversation history); response caching for identical requests; semantic caching for similar requests; embedding caching; caching intermediate results in multi-step pipelines; and keeping hot models loaded in GPU memory instead of reloading.

</details>

<a id="q-32"></a>
**32. Synchronous vs asynchronous inference: when do you use each?**

<details class="qa-answer">
<summary>Show answer</summary>

Synchronous: the client waits for the response (often streamed); use for interactive chat, autocomplete, and voice. Asynchronous: requests go into a queue, are processed in the background, and results are delivered by callback, polling or storage; use for long or batch jobs (document processing, evals, summarizing thousands of files), where it allows batching, higher utilization and cheaper batch APIs.

</details>

<a id="q-33"></a>
**33. How do FSDP and DeepSpeed ZeRO compare?**

<details class="qa-answer">
<summary>Show answer</summary>

Both shard parameters, gradients and optimizer states across data-parallel workers, gathering full parameters layer by layer just in time for compute. FSDP is PyTorch-native (FSDP2 uses per-parameter DTensor sharding) and is conceptually equivalent to ZeRO stage 3. DeepSpeed ZeRO offers selectable stages (1: optimizer states, 2: + gradients, 3: + parameters) plus extras like CPU/NVMe offload (ZeRO-Offload/Infinity) in a separate library. Choice is mostly ecosystem preference.

</details>

<a id="q-34"></a>
**34. How do TTFT, TPOT and throughput trade off against each other?**

<details class="qa-answer">
<summary>Show answer</summary>

TTFT: time to first token (queueing + prefill). TPOT (or inter-token latency): average time per subsequent token. Throughput: total tokens/s (or requests/s) across all users. Larger batches raise throughput but increase TPOT (each step does more work) and can increase TTFT (queueing, prefill contention). Chunked prefill, disaggregation and SLO-aware scheduling manage the trade-off; pick an operating point that maximizes goodput (requests meeting SLOs).

</details>

<a id="q-35"></a>
**35. How do you monitor and profile an inference deployment?**

<details class="qa-answer">
<summary>Show answer</summary>

Engine metrics (TTFT, ITL, end-to-end latency histograms, tokens/s, batch size, queue length, KV cache utilization, preemptions, prefix-cache hit rate) exported to Prometheus/Grafana; GPU metrics via DCGM (utilization, memory, SM activity, power); request tracing; and for deep profiling, PyTorch profiler or Nsight Systems/Compute to find slow kernels or communication bottlenecks. Alert on SLO breaches.

</details>

<a id="q-36"></a>
**36. How do you route requests to models based on difficulty and cost?**

<details class="qa-answer">
<summary>Show answer</summary>

Directing each request to the most appropriate model or deployment. Approaches: rules (by endpoint, tenant, input length), a classifier or small LLM that predicts difficulty, learned routers trained on which model succeeds (e.g. RouteLLM-style), or cascades (try a cheap model, escalate if confidence or validation fails). Track quality and cost per route, and keep fallbacks.

</details>

---

[← 20.3](practice-03-fine-tuning-alignment.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.5 →](practice-05-rag-retrieval.md)
