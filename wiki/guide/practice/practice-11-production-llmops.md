---
title: "Practice 20.11 — Running LLMs in Production"
aliases: []
tags: [guide, practice, llmops, production]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.11 — Running LLMs in Production

> **🎯 53 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 13: LLMOps & Production Engineering](../guide-13-llmops.md)

<a id="q-1"></a>
**1. How does prompt caching save cost and latency?**

<details class="qa-answer">
<summary>Show answer</summary>

The server stores the KV cache computed for a prompt prefix. When a later request starts with the exact same token prefix (system prompt, tool definitions, documents, earlier turns), it reuses those KV blocks and only prefills the new suffix. This cuts TTFT and cost (providers discount cached input tokens heavily). Requirements: exact prefix match, so put stable content first and variable content last; caches expire after minutes of inactivity. Engines implement it with hashed KV blocks (vLLM) or a radix tree (SGLang).

</details>

<a id="q-2"></a>
**2. What are the prefill and decode phases?**

<details class="qa-answer">
<summary>Show answer</summary>

Prefill processes all prompt tokens in parallel to build the KV cache and produce the first token (sets TTFT). Decode generates tokens one at a time, each attending to the cache (sets time per output token). They have different bottlenecks, so serving systems schedule and sometimes deploy them separately. (see [7.2](../guide-07-inference-serving.md#sec-7-2))

</details>

<a id="q-3"></a>
**3. Why is prefill limited by compute but decode by memory bandwidth?**

<details class="qa-answer">
<summary>Show answer</summary>

Prefill multiplies weight matrices by many token vectors at once (matrix–matrix), so each weight byte loaded is reused across hundreds of tokens: high arithmetic intensity, limited by FLOPs. Decode multiplies weights by one token vector per sequence (matrix–vector): every weight and KV byte is read for ~2 FLOPs, far below the GPU's FLOPs-to-bandwidth ratio, so speed is limited by memory bandwidth. Batching raises decode's intensity.

</details>

<a id="q-4"></a>
**4. How does chunked prefill protect tail latency?**

<details class="qa-answer">
<summary>Show answer</summary>

Long prompts are split into chunks that are processed across several scheduler iterations alongside ongoing decode steps, instead of one giant prefill that stalls every decoding request. Inter-token latency for active users stays smooth (better p99), and GPU utilization improves by mixing compute-bound and memory-bound work. Trade-off: slightly higher TTFT for the long prompt.

</details>

<a id="q-5"></a>
**5. What is prefill/decode disaggregation, and when is it worth it?**

<details class="qa-answer">
<summary>Show answer</summary>

Running prefill and decode on separate GPU pools and transferring the KV cache between them over fast interconnect. Each pool is tuned for its bottleneck (parallelism, batch size, even hardware type), and prefill bursts no longer interfere with decode latency. It pays off at large scale with strict TTFT and ITL SLOs and long prompts; at small scale the KV transfer and complexity aren't worth it.

</details>

<a id="q-6"></a>
**6. Walk through the lifecycle of an AI product from idea to production.**

<details class="qa-answer">
<summary>Show answer</summary>

Problem framing (is AI needed? success metrics) → data and feasibility check → prototype with prompting on a strong model → build an eval set → iterate (prompting, RAG, tools, fine-tuning) → safety review and red-teaming → staged rollout (shadow, canary, A/B) → monitoring of quality, cost and drift → feedback loop into evals and data → ongoing model upgrades and cost optimization.

</details>

<a id="q-7"></a>
**7. How does LLMOps differ from classic MLOps?**

<details class="qa-answer">
<summary>Show answer</summary>

LLMOps covers operating LLM applications: prompt versioning, eval suites with LLM judges, retrieval pipelines, guardrails, token cost tracking, tracing multi-step chains and agents, provider management and model upgrades. Traditional MLOps centers on training your own models: feature pipelines, training and retraining, model registries, and numeric metrics on labeled data. LLMOps deals more with non-deterministic open-ended outputs, third-party models and per-token costs.

</details>

<a id="q-8"></a>
**8. What does it take to serve LLMs in production?**

<details class="qa-answer">
<summary>Show answer</summary>

Either via managed APIs (behind a gateway with retries, fallbacks, caching, logging) or self-hosted with an inference engine (vLLM, SGLang, TensorRT-LLM, TGI) on GPUs: continuous batching, paged KV cache, quantization, tensor parallelism for large models, autoscaling on queue depth, streaming responses, health checks, and observability of TTFT, ITL, throughput and errors. (see [7.4–7.6](../guide-07-inference-serving.md#sec-7-4))

</details>

<a id="q-9"></a>
**9. What is quantization, and why use it?**

<details class="qa-answer">
<summary>Show answer</summary>

Storing weights (and optionally activations and KV cache) in fewer bits, e.g. FP16 → INT8/FP8 → INT4, to cut memory and speed up inference, especially memory-bound decoding. Methods include GPTQ, AWQ, SmoothQuant, FP8 and GGUF k-quants. (see [7.5](../guide-07-inference-serving.md#sec-7-5))

</details>

<a id="q-10"></a>
**10. Post-training quantization vs quantization-aware training: what breaks at 2–4 bits?**

<details class="qa-answer">
<summary>Show answer</summary>

Post-training quantization (PTQ) quantizes a trained model using a small calibration set (GPTQ, AWQ): cheap, works well at 8 bits and usually 4 bits. Quantization-aware training (QAT) simulates quantization during training so the model learns to tolerate it: costly, but best at very low bits. At 2–4 bits: outlier weights and channels get clipped, error accumulates across layers, and quality drops first on reasoning, math, long context, code and non-English text, even when perplexity looks fine. Mitigations: per-group scales, keeping sensitive layers higher precision, AWQ-style scaling, QAT.

</details>

<a id="q-11"></a>
**11. What would you monitor for an LLM application?**

<details class="qa-answer">
<summary>Show answer</summary>

System metrics (latency percentiles, TTFT, errors, rate limits, throughput), cost (tokens, cost per request and feature, cache hit rate), quality (sampled LLM-judge scores, groundedness, refusal rate, user feedback, task success), safety (flagged content, injection attempts, PII detections), and drift (input topic and length distributions, retrieval scores). Alert on anomalies and review sampled traces weekly. (see [13.4](../guide-13-llmops.md#sec-13-4))

</details>

<a id="q-12"></a>
**12. What does LLM observability give you?**

<details class="qa-answer">
<summary>Show answer</summary>

End-to-end visibility into LLM applications: traces of every request through each step (prompt, retrieved context, model call, tool calls, outputs), with tokens, latency, cost, model version and evaluation scores attached, so you can debug why a specific answer was bad. Tools: Langfuse, LangSmith, Arize Phoenix, Datadog/Honeycomb, OpenTelemetry GenAI semantic conventions.

</details>

<a id="q-13"></a>
**13. What are guardrails, and how are they built?**

<details class="qa-answer">
<summary>Show answer</summary>

Checks around the model that enforce policy: input guards (PII redaction, injection and jailbreak detection, topic filters) and output guards (schema validation, toxicity, PII leakage, groundedness, off-topic, policy compliance). Implement with classifiers (Llama Guard-style), rules and regex, LLM judges for nuanced checks, and frameworks (NeMo Guardrails, Guardrails AI). Decide actions per violation: block, redact, regenerate or escalate; measure false positives. (see [12.3](../guide-12-safety-security.md#sec-12-3))

</details>

<a id="q-14"></a>
**14. How do you filter unsafe AI outputs?**

<details class="qa-answer">
<summary>Show answer</summary>

Run outputs (streamed in chunks or complete) through moderation classifiers by category (hate, sexual, violence, self-harm), PII detectors, and custom policy checks; apply per-category thresholds; block, mask or regenerate on violation; log for review; and tune thresholds with labeled data to balance over-blocking against misses. For streaming, buffer briefly or moderate incrementally.

</details>

<a id="q-15"></a>
**15. How do you estimate what an AI feature will cost to run?**

<details class="qa-answer">
<summary>Show answer</summary>

Requests/day × (input tokens × input price + output tokens × output price), including hidden calls (query rewriting, reranking, judges, retries, tool loops), embeddings and vector DB costs, and for self-hosting, GPU-hours from benchmarked throughput plus headroom. Model growth and apply discounts (caching, batch APIs). (see [15.2](../guide-15-system-design.md#sec-15-2))

</details>

<a id="q-16"></a>
**16. What are the main levers for cutting inference cost?**

<details class="qa-answer">
<summary>Show answer</summary>

Route to the smallest adequate model; prompt caching; shorter prompts and fewer retrieved chunks; cap output length; response and semantic caching; batch APIs for offline jobs; distill a fine-tuned small model for high-volume tasks; and for self-hosting, quantization, continuous batching, higher utilization and spot or reserved capacity. (see [7.7](../guide-07-inference-serving.md#sec-7-7))

</details>

<a id="q-17"></a>
**17. How do you A/B test an LLM feature?**

<details class="qa-answer">
<summary>Show answer</summary>

Randomize users (not requests) into variants; define a primary metric (task success, retention, thumbs-up rate) plus guardrail metrics (latency, cost, safety, escalation); compute sample size for the expected effect; run long enough for novelty effects to fade; complement with LLM-judge scoring on sampled traffic; and analyze with proper statistics. Offline evals first so only promising variants reach A/B.

</details>

<a id="q-18"></a>
**18. How does CI/CD change for AI applications?**

<details class="qa-answer">
<summary>Show answer</summary>

On top of unit and integration tests, every change to prompts, models, retrieval or tools runs an eval suite (deterministic checks and LLM judges) with thresholds that gate merges; results are compared with the baseline because outputs are non-deterministic. Deploys use shadow and canary stages with quality monitoring, and prompts and model versions are treated as deployable artifacts.

</details>

<a id="q-19"></a>
**19. How do you version and ship prompts?**

<details class="qa-answer">
<summary>Show answer</summary>

Store prompts in source control or a prompt registry with versions, owners and change history; reference prompt versions explicitly in code; log the prompt version with each request; require eval runs before promoting a version; and support rollback and A/B of prompt versions. Keep prompts tied to the model they were tuned for.

</details>

<a id="q-20"></a>
**20. How do you version models and roll back safely?**

<details class="qa-answer">
<summary>Show answer</summary>

Pin exact model versions (dated snapshots, not aliases like "latest"); record the version in logs; test new versions with evals and shadow traffic; roll out gradually behind flags; and keep the previous version deployable for instant rollback. Provider deprecations need migration plans and re-tuned prompts.

</details>

<a id="q-21"></a>
**21. How do you rate-limit an LLM API?**

<details class="qa-answer">
<summary>Show answer</summary>

Token buckets per key, user or tenant measured in tokens and requests; separate limits for input and output tokens; priority tiers; queue rather than reject bursts when latency allows; return 429 with Retry-After; and on the client side, respect provider limits with backoff and concurrency control. Distributed limiters use Redis or the gateway.

</details>

<a id="q-22"></a>
**22. How do you swap or upgrade models without downtime?**

<details class="qa-answer">
<summary>Show answer</summary>

Run old and new models side by side; evaluate offline; shadow traffic; canary a small percentage with monitoring; gradually shift traffic via flags or the router; keep fallbacks to the old model; for self-hosted, rolling updates with warmed replicas (weights preloaded) behind load balancers.

</details>

<a id="q-23"></a>
**23. How do feature flags help AI deployments?**

<details class="qa-answer">
<summary>Show answer</summary>

Toggling models, prompts, features and degraded modes at runtime without redeploying: gradual rollout by user segment, instant kill switches when quality or safety issues appear, A/B experiments, and quick fallback to non-AI paths.

</details>

<a id="q-24"></a>
**24. What should you log and trace in an LLM app?**

<details class="qa-answer">
<summary>Show answer</summary>

Trace each request with spans for every step (retrieval, model calls, tool calls, guardrails) including inputs, outputs, tokens, latency, cost, model and prompt versions, using OpenTelemetry or an LLM observability platform. Redact PII before storing, set retention policies, and link traces to user feedback and eval scores.

</details>

<a id="q-25"></a>
**25. How do you handle personal data flowing through LLMs?**

<details class="qa-answer">
<summary>Show answer</summary>

Minimize what's sent; detect and redact or tokenize PII before the model (Presidio-style detectors, regex, NER) and re-hydrate after if needed; use providers with zero-retention agreements or self-host for sensitive workloads; scan outputs for leakage; restrict and encrypt logs; and follow GDPR/HIPAA requirements for consent, retention and deletion.

</details>

<a id="q-26"></a>
**26. What is an LLM gateway, and why put one in front of providers?**

<details class="qa-answer">
<summary>Show answer</summary>

A central proxy between applications and model providers that handles auth, routing, fallbacks, rate limits, quotas, caching, guardrails, logging and cost tracking in one place, so applications use one consistent API and policy is enforced centrally. (see [20.12 Q36](practice-12-design-rounds.md#q-36))

</details>

<a id="q-27"></a>
**27. How does token streaming work?**

<details class="qa-answer">
<summary>Show answer</summary>

The server sends each token (or small group) to the client as soon as it is generated instead of waiting for the full response, usually via Server-Sent Events or WebSockets. Each event carries a text delta; the client appends deltas and renders progressively. It doesn't speed up total generation but cuts perceived latency to roughly TTFT.

</details>

<a id="q-28"></a>
**28. How do you implement streaming end to end?**

<details class="qa-answer">
<summary>Show answer</summary>

Call the model with streaming enabled; forward deltas from your backend to the client over SSE (or WebSockets) without buffering (disable proxy buffering); handle partial JSON or tool-call deltas by accumulating; support client cancellation to stop generation; apply moderation incrementally; and handle reconnects and timeouts.

</details>

<a id="q-29"></a>
**29. What makes vLLM fast?**

<details class="qa-answer">
<summary>Show answer</summary>

An open-source inference engine built around PagedAttention: the KV cache is stored in fixed-size blocks with a block table, removing fragmentation and enabling sharing (prefix caching, parallel sampling). It uses continuous batching at iteration level, plus chunked prefill, speculative decoding, quantization support, tensor and pipeline parallelism, multi-LoRA serving and an OpenAI-compatible server.

</details>

<a id="q-30"></a>
**30. What makes SGLang different?**

<details class="qa-answer">
<summary>Show answer</summary>

An inference engine and frontend language focused on structured, multi-call LLM programs. Its RadixAttention keeps KV caches in a radix tree so shared prefixes across requests and calls (few-shot, multi-turn, agent loops) are reused automatically. It also offers fast constrained decoding (compressed finite-state machines for JSON and regex), an efficient scheduler with continuous batching, and strong performance for agentic and structured workloads.

</details>

<a id="q-31"></a>
**31. What does TensorRT-LLM optimize?**

<details class="qa-answer">
<summary>Show answer</summary>

NVIDIA's library that compiles models into optimized TensorRT engines: fused and hand-tuned CUDA kernels, FP8/INT4 quantization, in-flight batching, paged KV cache, speculative decoding and multi-GPU parallelism, typically deployed with Triton Inference Server. It often gives top performance on NVIDIA GPUs at the cost of a build step and less flexibility.

</details>

<a id="q-32"></a>
**32. How does llama.cpp run big models on ordinary hardware?**

<details class="qa-answer">
<summary>Show answer</summary>

A C/C++ inference engine with no heavy dependencies. It runs quantized models in the GGUF format (2–8-bit k-quants), memory-maps weights for fast loading, uses optimized SIMD kernels for CPUs (AVX, NEON) and backends for Apple Metal, CUDA, Vulkan and others, and can split layers between CPU and GPU. Quantization makes 7–70B models fit in laptop memory.

</details>

<a id="q-33"></a>
**33. What does Ollama add on top of llama.cpp?**

<details class="qa-answer">
<summary>Show answer</summary>

A user-friendly wrapper around llama.cpp: it downloads and manages models from a library (with Modelfiles for system prompts and parameters), runs a local server with a simple REST API (and OpenAI-compatible endpoints), loads and unloads models on demand, and picks hardware acceleration automatically. Great for local development; less suited to high-throughput serving.

</details>

<a id="q-34"></a>
**34. How do you choose between vLLM, SGLang and TensorRT-LLM?**

<details class="qa-answer">
<summary>Show answer</summary>

*vLLM*: broad model support, mature community, easy deployment; a strong default. *SGLang*: heavy prefix reuse (multi-turn, agents, few-shot), structured output, high-performance serving of DeepSeek-style and MoE models. *TensorRT-LLM*: squeezing maximum throughput and latency on NVIDIA hardware when you can invest in engine builds. Benchmark all on your models and traffic.

</details>

<a id="q-35"></a>
**35. Which SLAs and metrics matter for production AI?**

<details class="qa-answer">
<summary>Show answer</summary>

Latency (TTFT and end-to-end p50/p95/p99, inter-token latency), throughput (requests/s, tokens/s), availability (e.g. 99.9%), error rate, cost per request, and quality SLOs (eval scores, groundedness, task success), plus safety metrics. Goodput (requests meeting the SLO) captures the latency–throughput trade-off.

</details>

<a id="q-36"></a>
**36. Cloud vs on-device inference: what are the trade-offs?**

<details class="qa-answer">
<summary>Show answer</summary>

*Cloud*: biggest models and best quality, easy updates, central monitoring; but network latency, per-token cost, connectivity dependence and data leaving the device. *On-device*: privacy, offline use, low latency, no per-call cost; but small models, limited memory and battery, fragmented hardware and harder updates. Hybrid routing gets the best of both.

</details>

<a id="q-37"></a>
**37. How do you fall back when the main model is down or rate-limited?**

<details class="qa-answer">
<summary>Show answer</summary>

Detect failures quickly (timeouts, 429/5xx, health checks); retry with backoff for transient errors; circuit breaker; route to an alternate provider or region with an equivalent model, then a smaller model, then cached or canned responses; keep prompts portable and test fallbacks in CI; queue non-urgent work.

</details>

<a id="q-38"></a>
**38. How do you get structured output reliably at scale?**

<details class="qa-answer">
<summary>Show answer</summary>

Prefer native structured-output or JSON-schema modes and constrained decoding (guaranteed valid syntax); define schemas with Pydantic; validate semantics (value ranges, cross-field rules); on failure, retry with the validation error; keep schemas simple (flat, few optional fields); and monitor parse-failure rates.

</details>

<a id="q-39"></a>
**39. How do you handle long contexts efficiently in production?**

<details class="qa-answer">
<summary>Show answer</summary>

Retrieve only what's needed instead of sending everything; compress context (summaries, extractive compression like LLMLingua, dropping old tool outputs); put stable content first for prefix caching; chunked prefill for long prompts; KV cache quantization; and use long-context models only where whole-document reasoning is necessary.

</details>

<a id="q-40"></a>
**40. What is semantic routing, and how do you build it?**

<details class="qa-answer">
<summary>Show answer</summary>

Routing requests by meaning to the right model, prompt or pipeline. Implement with embedding similarity to labeled example utterances per route, a small classifier, or an LLM router; route by intent (FAQ vs coding vs refund) or difficulty (simple → cheap model, complex → frontier). Measure routing accuracy and quality versus cost, with a fallback route for low confidence.

</details>

<a id="q-41"></a>
**41. How do you keep API keys and secrets safe in LLM apps?**

<details class="qa-answer">
<summary>Show answer</summary>

Store secrets in a secret manager (Vault, AWS Secrets Manager), never in code, prompts or logs; inject at runtime; rotate regularly; use per-service scoped keys and short-lived tokens; keep provider keys server-side (never in clients); tools receive credentials from the harness, not from the model's context; and scan repos and logs for leaks.

</details>

<a id="q-42"></a>
**42. Scenario: latency spikes every day at peak. How do you stabilize it?**

<details class="qa-answer">
<summary>Show answer</summary>

Find where time goes (queueing, provider latency, long prompts). Then: provisioned or reserved capacity, multiple providers or regions with load balancing, request prioritization and queueing, prompt caching, shorter prompts and outputs, routing simple requests to smaller models, autoscaling on queue depth for self-hosted, and timeouts with fallback.

</details>

<a id="q-43"></a>
**43. Scenario: p99 latency doubled after a deploy, but the model didn't change. How do you find the cause?**

<details class="qa-answer">
<summary>Show answer</summary>

Compare traces before and after by stage. Likely culprits: longer prompts (template change, more retrieved chunks or history), output length increase, lost prompt-cache hits (prefix changed, e.g. a timestamp moved to the top), new sequential calls (extra guardrail or tool), retry storms, connection pooling or timeout config changes, or a dependency (vector DB) slowing down. Roll back if needed, then bisect the change.

</details>

<a id="q-44"></a>
**44. Scenario: the LLM bill is too high. How do you cut it without hurting quality?**

<details class="qa-answer">
<summary>Show answer</summary>

Attribute cost by feature and call type first. Then: model routing, prompt caching, trimming prompts and context, capping outputs, response caching, batch APIs for offline work, removing redundant calls (judges on every request, unnecessary retries), and distilling high-volume tasks into a fine-tuned small model, verifying each change on the eval set.

</details>

<a id="q-45"></a>
**45. Scenario: you hit provider rate limits at peak. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Client-side token-aware rate limiting and concurrency caps; queue and smooth bursts; exponential backoff with jitter on 429; request higher limits or provisioned throughput; spread load across keys, regions or providers; cache responses; reduce tokens per request; and prioritize interactive traffic over batch.

</details>

<a id="q-46"></a>
**46. Scenario: you need to move off a single LLM provider with zero downtime. How?**

<details class="qa-answer">
<summary>Show answer</summary>

Introduce an abstraction layer or gateway with a common API; maintain provider-specific prompt variants tested against your eval set; run the new provider in shadow, then canary, then gradual traffic shift; keep both active for failover; and watch quality, latency and cost per provider.

</details>

<a id="q-47"></a>
**47. Scenario: the system handles 100 requests/s but fails at 5,000. How do you scale it?**

<details class="qa-answer">
<summary>Show answer</summary>

Load-test to find the bottleneck (app servers, connection pools, database, vector DB, provider limits, GPUs). Then: async I/O and stateless horizontally scaled services; connection pooling; queues for async work with backpressure; caching; autoscaling (on queue depth for GPU services); rate limiting and load shedding for overload; and capacity agreements with providers.

</details>

<a id="q-48"></a>
**48. Scenario: a traffic spike takes the service down. How do you survive peaks?**

<details class="qa-answer">
<summary>Show answer</summary>

Admission control and load shedding (reject or queue low-priority requests early); autoscaling with pre-warmed capacity; graceful degradation (smaller models, cached responses, disabling expensive features); queue-based buffering; circuit breakers to protect dependencies; and capacity planning for known peaks.

</details>

<a id="q-49"></a>
**49. Scenario: one provider's outage took down everything. How do you remove single points of failure?**

<details class="qa-answer">
<summary>Show answer</summary>

Multi-provider and multi-region routing with health checks and automatic failover; self-hosted fallback models for critical paths; circuit breakers; cached and degraded modes; redundant vector stores and databases; regular failover drills; and dependency mapping to find other single points of failure.

</details>

<a id="q-50"></a>
**50. Scenario: a chain of LLM calls fails whenever one step breaks. How do you make it resilient?**

<details class="qa-answer">
<summary>Show answer</summary>

Make each step retryable and idempotent with timeouts; validate outputs between steps; per-step fallbacks (alternate model, simpler logic, skip optional steps); durable workflow execution with checkpoints (e.g. Temporal) so failures resume instead of restart; partial results when possible; and alert with trace context.

</details>

<a id="q-51"></a>
**51. Scenario: nobody can tell which pipeline step is failing. How do you add visibility?**

<details class="qa-answer">
<summary>Show answer</summary>

Instrument every step with distributed tracing (OpenTelemetry spans or an LLM observability tool) capturing inputs, outputs, latency, tokens, errors and versions; propagate a request ID; structured logs; per-step metrics and dashboards; automated eval scores on sampled traces; and alerts on per-step error and latency anomalies.

</details>

<a id="q-52"></a>
**52. Scenario: accuracy fell sharply after quantization. How do you win it back?**

<details class="qa-answer">
<summary>Show answer</summary>

Find which tasks degraded. Use a better method (AWQ or GPTQ with a representative calibration set from your domain); smaller group sizes; keep sensitive layers (embeddings, LM head, first and last layers) at higher precision; try FP8 instead of INT4; use QAT or quantization-aware fine-tuning (e.g. LoRA on top of the quantized model); or choose a larger model quantized more aggressively instead of a small model.

</details>

<a id="q-53"></a>
**53. Scenario: one broken AI component can take down the whole platform. How do you contain failures?**

<details class="qa-answer">
<summary>Show answer</summary>

Isolate components (bulkheads, separate resource pools), timeouts and circuit breakers on every AI dependency, defined fallback behavior per feature (non-AI path, cached results, reduced functionality), async processing for non-critical work, feature flags as kill switches, and chaos testing to verify that failures stay contained.

</details>

---

[← 20.10](practice-10-safety-governance.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.12 →](practice-12-design-rounds.md)
