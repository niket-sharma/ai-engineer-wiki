---
title: "Part 13 — LLMOps & Production Engineering"
aliases: []
tags: [guide, llmops, production]
related: ["[[ab-testing]]", "[[model-monitoring]]", "[[model-routing]]", "[[observability-llm]]", "[[offline-vs-online-eval]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 13 — LLMOps & Production Engineering

> **⏱ ~2 min read** · **Practice:** [Running LLMs in Production (53 Qs)](practice/practice-11-production-llmops.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-13-1"></a>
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

<!-- crosslink:start -->
**Deep dives:** [[observability-llm]]
<!-- crosslink:end -->

<a id="sec-13-2"></a>
## 13.2 Reliability patterns

- **Timeouts, retries with exponential backoff + jitter**, idempotency keys.
- **Fallback chains**: primary model → secondary provider → cached/canned response.
- **Streaming** responses to cut perceived latency.
- **Schema validation + repair**: validate JSON with Pydantic; on failure, re-prompt with the error or use constrained decoding.
- **Circuit breakers** on failing dependencies.
- **Model version pinning**; test before upgrading (behavior changes between versions).

<!-- crosslink:start -->
**Deep dives:** [[model-routing]]
<!-- crosslink:end -->

<a id="sec-13-3"></a>
## 13.3 Caching

- **Exact-match cache** on (model, prompt, params).
- **Semantic cache**: embed the query, return a cached answer if similarity > threshold (risk: wrong answers for subtly different queries; tune threshold and scope).
- **Provider prompt caching**: reuse KV for long, stable prefixes; big savings on cost and TTFT.

<a id="sec-13-4"></a>
## 13.4 Monitoring metrics

- **System**: latency (TTFT, p50/p95/p99), throughput, error rates, rate-limit hits, GPU utilization, KV cache usage, queue depth.
- **Cost**: tokens in/out per request, cost per user/feature, cache hit rate.
- **Quality**: online judge scores, groundedness, refusal rate, user feedback, escalation/handoff rate, task success.
- **Drift**: input distribution shifts (topic clusters, language, length), retrieval hit-rate changes, embedding drift.
- **Safety**: flagged inputs/outputs, injection attempts, PII detections.

<!-- crosslink:start -->
**Deep dives:** [[model-monitoring]] · [[observability-llm]]
<!-- crosslink:end -->

<a id="sec-13-5"></a>
## 13.5 Experimentation

- Offline eval → shadow mode (run new version silently) → canary (small % traffic) → A/B test → full rollout.
- Define guardrail metrics (latency, cost, safety) alongside the primary metric.
- Feedback loop: production failures become new eval cases and training data (the "data flywheel").

<!-- crosslink:start -->
**Deep dives:** [[ab-testing]] · [[offline-vs-online-eval]]
<!-- crosslink:end -->

---

[← Part 12](guide-12-safety-security.md) · [Guide Hub](index.md) · [Part 14 →](guide-14-reasoning-multimodal.md)
