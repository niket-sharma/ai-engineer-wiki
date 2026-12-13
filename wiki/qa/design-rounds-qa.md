---
title: "LLM System Design Rounds Q&A"
tags: [qa, system-design, architecture, rag, serving]
related: ["[[rag-pipeline-design]]", "[[llm-serving-infra]]", "[[search-system-design]]", "[[embedding-service-design]]", "[[recommendation-system-design]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# LLM System Design Rounds Q&A

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Section 20.12). For collapsible flashcards, see [[practice-12-design-rounds]].

---

## L3 — Scenarios & System Design

### Q1. Design a voice agent that holds natural real-time conversations over the phone or in a browser.

**A:** *Pipeline*: client audio over WebRTC → voice activity detection (VAD) → streaming ASR → turn detection → LLM (streaming, with tools) → sentence chunking → streaming TTS → audio back. *Hard parts*: end-to-end latency under ~800 ms (stream every stage, start TTS on the first sentence, co-locate services, speculative generation on partial transcripts); barge-in (stop TTS and cancel generation when the user speaks); turn-taking (semantic end-of-turn models, not just silence); tool latency (filler phrases). *Alternative*: native speech-to-speech model for lower latency, less control. *Metrics*: time to first audio, interruption handling, ASR word error rate, task success, call containment.

---

### Q2. Design a ChatGPT-style assistant end to end, from training data to serving.

**A:** *Data*: web crawl, code, books → filtering, dedup, decontamination → tokenizer. *Pretraining*: decoder-only transformer, 3D/FSDP parallelism, checkpointing, monitoring loss and MFU. *Post-training*: SFT → preference optimization (RLHF/DPO) → RL on verifiable tasks → safety tuning; extensive evals and red-teaming. *Serving*: API gateway (auth, rate limits, moderation) → router → inference fleet (continuous batching, paged KV cache, prefix caching, speculative decoding, quantization, TP across GPUs) → streaming SSE. *Product*: conversation storage, memory, tools (search, code, files), safety classifiers, feedback collection feeding the data flywheel. *Metrics*: TTFT, tokens/s, cost per token, quality evals, user satisfaction.

---

### Q3. Design a chat-with-your-documents product.

**A:** Upload → parse (layout-aware, OCR) → chunk → embed → vector + keyword index with doc IDs. Query: rewrite with chat history → hybrid retrieve → rerank → prompt with citations → stream answer → show sources. *Hard parts*: parsing quality, chunking, grounding and "not found" behavior, per-user isolation. *Eval*: retrieval recall@k, faithfulness, answer correctness on a labeled set. (see [[guide-15-system-design#sec-15-3]])

---

### Q4. Design a company-wide knowledge assistant over about 10M documents that respects each user's permissions.

**A:** Connectors with incremental sync; ACLs stored per chunk and refreshed independently of content; hybrid sharded index (≈100M chunks → compressed vectors, IVF-PQ or DiskANN, or tenant/source partitions); permission filters applied *inside* retrieval; reranker; LLM with citations; no cross-user answer caching; audit logs. *Hard parts*: permission freshness, scale and cost of embedding, conflicting and stale documents (authority and recency metadata), indirect prompt injection from documents. (see [[guide-15-system-design#sec-15-3]])

---

### Q5. Design the memory system for a personal assistant.

**A:** *Layers*: working context (current conversation), session summaries, long-term profile facts (preferences, people, projects) as structured records, and episodic memory (past conversations, embedded for retrieval). *Write path*: after each turn, an extraction step proposes durable facts; dedupe and update instead of append; respect sensitive-data rules and user consent. *Read path*: load the profile always; retrieve relevant episodes by similarity and recency. *Controls*: user can view, edit and delete; expiry for stale facts; no inference of sensitive attributes. *Eval*: recall accuracy, wrong-memory rate, user corrections.

---

### Q6. Design an agent that researches a question across many sources and writes a cited report.

**A:** Orchestrator plans the question into sub-questions → parallel subagents search the web or internal sources, read pages, extract findings with citations → orchestrator checks coverage, launches follow-up searches → synthesis writes a report with sources → a verification pass checks claims against cited pages. *Hard parts*: source quality and diversity, citation accuracy, deduplication, cost control (budget per run), time limits, prompt injection from web pages. *Eval*: factual accuracy, citation correctness, coverage versus expert reports, cost and latency.

---

### Q7. Design a customer-support system built from cooperating agents.

**A:** Triage agent classifies intent and urgency → specialist agents (billing, technical, orders) with scoped tools → policy enforcement in tool code → escalation agent hands off to humans with a summary. Shared conversation state and customer context; human-in-the-loop for refunds over a threshold. *Eval*: resolution rate, policy-violation rate, escalation precision, CSAT, handle time; simulated customers for offline testing. (see [[guide-15-system-design#sec-15-4]])

---

### Q8. Design an assistant that runs on a phone or laptop without the cloud.

**A:** Small quantized model (1–4B, 4-bit) running with an on-device runtime (Core ML, MLX, llama.cpp, ExecuTorch, ONNX Runtime) using the NPU/GPU; local retrieval over on-device data; tool calls to OS APIs (calendar, messages) with permissions. Hybrid routing: easy or private requests on device, hard ones to the cloud with user consent. *Hard parts*: memory and battery limits, thermal throttling, model updates (ship LoRA adapters instead of full models), privacy. *Metrics*: latency, tokens/s, battery per query, on-device success rate.

---

### Q9. Design search across text, images and video.

**A:** Ingest media → generate embeddings in a shared space (CLIP/SigLIP for images; sampled video frames plus ASR transcripts for video) → also generate captions, OCR and tags for text search → vector index plus keyword index plus metadata. Query (text or image) → embed → hybrid retrieval across modalities → rerank (cross-modal model) → results with timestamps for video segments. *Hard parts*: video cost (keyframe sampling, scene detection), storage, freshness, moderation.

---

### Q10. Design an internal platform that serves open-weights LLMs to many teams.

**A:** Gateway (auth, quotas, priority classes) → router with prefix/KV-aware load balancing → model replicas running vLLM/SGLang/TensorRT-LLM (continuous batching, paged KV, prefix caching, chunked prefill, FP8) with tensor parallelism for large models → autoscaling on queue depth and KV utilization → multi-LoRA for tenant fine-tunes → observability (TTFT/ITL histograms, tokens/s, preemptions). Weights on fast storage to cut cold starts; disaggregated prefill/decode at large scale. (see [[guide-15-system-design#sec-15-5]])

---

### Q11. Design a platform for evaluating LLMs and LLM applications.

**A:** Versioned dataset registry → runner that executes model/prompt/pipeline configs in parallel with output caching → graders (deterministic checks, validated LLM judges, human review UI with agreement tracking) → results store with per-slice metrics, confidence intervals and run diffs → CI gating on regressions → online sampling of production traces into new datasets. (see [[guide-15-system-design#sec-15-6]])

---

### Q12. Design an image generation service at consumer scale.

**A:** Prompt → safety filter → optional prompt enhancement LLM → queue (GPU jobs are seconds long) → latent diffusion model workers (batched, fewer steps with distilled samplers, FP16/FP8) → VAE decode → output safety classifier → watermark and provenance metadata (C2PA) → CDN. Features: variations, upscaling, inpainting. *Hard parts*: GPU cost and queueing, latency (distilled few-step models), abuse prevention (NSFW, real people, copyrighted characters), fair scheduling across users and tiers.

---

### Q13. Design a service that generates songs from a prompt.

**A:** Text prompt or lyrics → safety and copyright filters (block named artists and copyrighted lyrics) → model generating audio tokens (neural audio codec tokens via an autoregressive transformer, or latent diffusion over spectrograms/latents) conditioned on style, lyrics and duration → vocal and instrument synthesis → codec decode → mastering → watermark. *Hard parts*: long-range musical structure, lyric alignment, generation time (stream the first seconds), copyright and training-data provenance, near-duplicate detection against existing songs.

---

### Q14. Design a text-to-video service.

**A:** Prompt → safety → prompt rewriting → diffusion transformer over spatio-temporal latent patches (video VAE compresses frames) → multi-GPU generation (sequence parallelism, minutes per clip) → upscaling and frame interpolation → safety classifiers on frames → watermarking and C2PA metadata → delivery. *Hard parts*: enormous compute (queue, priority tiers, quotas), temporal consistency, latency expectations, misuse (deepfakes of real people), storage and bandwidth.

---

### Q15. Design an autonomous coding agent.

**A:** Harness with tools: file read/search (grep, glob, AST index), edit/patch, shell (sandboxed), tests, git. Loop: understand task → explore repo → plan → edit → run tests and linters → read errors → iterate → summarize diff for review. Context management: repo map, retrieval of relevant files, compaction, subagents for exploration. Safety: sandbox, permission prompts for risky commands, no production credentials. *Eval*: SWE-bench-style task success, test pass rate, human review acceptance, cost per task.

---

### Q16. Design AI code completion plus automated code review.

**A:** *Generation*: IDE plugin with low-latency completion (small model, fill-in-the-middle, speculative decoding) plus chat/agent mode with repo retrieval. *Review*: on PR open, fetch diff and related files → static analysis and tests → LLM reviewer comments on bugs, security and style with line anchors → severity ranking → developer feedback (accept/dismiss) feeds evals. *Hard parts*: false-positive noise (precision over recall), context for large diffs, secrets in code. *Metrics*: suggestion acceptance rate, comment usefulness, bugs caught.

---

### Q17. Design an AI content moderation pipeline.

**A:** Tiered: cheap filters (hash matching for known bad content, keyword and regex) → fast classifiers per policy category → LLM judge with the written policy for borderline cases → human review queue for appeals and uncertain cases. Policies versioned; thresholds per category and market; feedback loop from human decisions to retrain. *Metrics*: precision/recall per category, review volume, latency, appeal overturn rate. *Hard parts*: adversarial evasion, cultural context, reviewer wellbeing.

---

### Q18. Design a real-time recommendation system and explain where LLMs fit.

**A:** Candidate generation (two-tower embeddings with ANN, collaborative filtering, trending) → ranking model (gradient boosting or deep model on user, item and context features from a feature store with real-time event streams) → re-ranking for diversity, freshness and business rules → serve under ~100 ms. LLMs mostly offline: item enrichment, embeddings, explanations, cold-start descriptions. *Metrics*: CTR, conversion, watch time, diversity; A/B tests.

---

### Q19. Design an AI email assistant.

**A:** Connect via OAuth to the mailbox; ingest and index emails (embeddings plus metadata); features: triage and prioritization (classifier), summaries of threads, draft replies in the user's style (few-shot from sent mail), search Q&A, scheduling via calendar tools. Drafts only by default; sending requires user approval. *Hard parts*: privacy and data retention, prompt injection inside incoming emails, style personalization, latency for large mailboxes.

---

### Q20. Design a clinical decision-support assistant.

**A:** Clinician-facing decision support, not autonomous diagnosis. Inputs: structured EHR data, notes, labs, images → RAG over vetted clinical guidelines and literature → differential diagnosis with evidence citations and confidence → clinician reviews and decides. Guardrails: scope limits, uncertainty display, contraindication checks, audit logging, HIPAA-compliant hosting, bias evaluation across demographics. Regulatory path (medical device rules). *Eval*: expert-validated case sets, calibration, safety-critical error rates.

---

### Q21. Design a fraud detection system that uses LLMs where they actually help.

**A:** Core real-time scoring stays with fast ML models (gradient boosting, graph features) on transaction streams under tight latency. LLMs add value around it: summarizing cases for investigators, extracting signals from unstructured text (support chats, descriptions), generating explanations, and agentic investigation tools. *Hard parts*: latency, adversaries adapting, class imbalance, explainability for regulators. *Metrics*: precision/recall at operating thresholds, dollar loss prevented, investigator time saved.

---

### Q22. Design a pipeline that pulls structured data out of messy documents.

**A:** Ingest → classify document type → parse (OCR or VLM for scans and layouts) → schema-specific extraction with constrained JSON output → validation rules (totals add up, dates valid, cross-field checks) → confidence scoring → low-confidence fields to a human review UI → corrections become training and eval data. *Metrics*: field-level precision/recall, straight-through processing rate, review time.

---

### Q23. Design natural-language querying over a warehouse with thousands of tables.

**A:** Schema retrieval is the core problem: index table and column descriptions, sample values, and past queries; retrieve the relevant tables for each question (embedding + keyword + join graph). Then generate SQL with examples of similar verified queries, validate (parse, permission check, read-only, cost limits via EXPLAIN), execute, and self-correct on errors. Semantic layer or metrics definitions for business terms. *Eval*: execution accuracy on a gold question set; show the SQL to users for trust.

---

### Q24. Design an adaptive tutoring assistant.

**A:** Learner model (skills mastered, misconceptions, pace) updated from interactions; content RAG over curriculum materials; tutoring LLM that asks questions and gives hints rather than answers (Socratic prompting); adaptive scheduling (spaced repetition); progress dashboards for learners and teachers. Guardrails for minors, accuracy checks on explanations. *Metrics*: learning gains (pre/post tests), engagement, retention.

---

### Q25. Design a system that migrates a large codebase automatically.

**A:** Static analysis to build the dependency graph and plan migration order → deterministic codemods where possible (AST transforms) → LLM agent for the rest, file by file, with context of APIs and examples → compile, type-check and run tests after each change → iterate on failures → small reviewable PRs. *Hard parts*: test coverage gaps (generate characterization tests first), behavior equivalence, large-scale orchestration. *Metrics*: % files migrated automatically, test pass rate, reviewer edits.

---

### Q26. Design an AI contract review tool for lawyers.

**A:** Ingest contracts → parse with layout and clause segmentation → clause classification and extraction (parties, dates, obligations, risky clauses) → compare against playbook positions via RAG over precedent clauses → flag deviations with citations and suggested redlines → lawyer review UI. *Hard parts*: precision on high-stakes clauses, confidentiality (private deployment), explainability, versioning. *Eval*: clause-level precision/recall against lawyer labels.

---

### Q27. Design a chatbot that remembers users across sessions.

**A:** Session store for recent conversations; post-session summarization; fact extraction into a user profile store; episodic vector store of past sessions; at session start, load the profile and retrieve relevant past episodes; let users view and delete memory; guard against storing sensitive data and against memory poisoning. *Eval*: correct recall, contradiction rate, user satisfaction.

---

### Q28. How do you trade latency against quality when designing AI systems?

**A:** Set latency budgets per stage. Use model routing (small models for easy requests), streaming, parallel calls, caching, fewer retrieved chunks, speculative decoding, and async processing for non-interactive work. Measure the quality curve against latency on an eval set and choose the operating point per use case; offer "fast" vs "thorough" modes.

---

### Q29. Which caching layers would you put in an LLM application?

**A:** Layers: provider prompt caching (stable prefix first), exact-match response cache keyed on normalized prompt + model + parameters, semantic cache for similar queries (with a tuned threshold and per-tenant scope), embedding cache, retrieval-result cache, and tool-result cache. Set TTLs and invalidation on data changes; never share personalized answers across users.

---

### Q30. How do you design rate limits and cost controls for AI APIs?

**A:** Token-aware rate limits (tokens per minute, not just requests) per user, team and API key using token buckets; budgets and alerts per team; quota tiers; request size caps (max input and output tokens); priority queues; cost attribution through tags in a gateway; and dashboards of cost per feature.

---

### Q31. How do you plan failover and fallbacks for AI services?

**A:** Timeouts and retries with backoff and jitter; circuit breakers per provider; fallback chain (primary model → alternate provider or region → smaller model → cached or canned response); keep prompts compatible across models and test fallbacks regularly; route by health checks; graceful messaging to users.

---

### Q32. How do you make an AI system highly available and fault tolerant?

**A:** Remove single points of failure: multiple model providers or regions, replicated vector stores and databases, stateless app servers behind load balancers, durable queues for async work, health checks and automatic failover, idempotent operations, checkpointed long tasks, chaos testing, and SLOs with error budgets.

---

### Q33. How should an AI product behave when the model is down?

**A:** Define degraded modes ahead of time: switch to a smaller or alternate model, serve cached answers, fall back to non-AI features (keyword search instead of RAG answers, rule-based routing), queue requests for later, and show clear user messaging. Feature flags to switch modes quickly; keep the core product usable without AI.

---

### Q34. What matters when deploying AI systems across several regions?

**A:** Data residency and regulatory constraints (keep EU data in the EU); model availability per region; GPU capacity differences; latency-based routing; replicating vector indexes and keeping them consistent; failover between regions; and per-region cost.

---

### Q35. Design product search for an online store.

**A:** Query understanding (spell correction, intent, attribute extraction such as color, size and price via a small model) → hybrid retrieval (BM25 + embeddings over product text and images) → learning-to-rank on behavioral signals → personalization → filters and facets. LLMs offline for catalog enrichment and attribute extraction, synonyms, and online optionally for conversational shopping. Latency target ~100 ms without LLMs in the hot path. *Metrics*: conversion, zero-result rate, CTR, revenue per search.

---

### Q36. Design an organization-wide AI gateway in front of all LLM providers.

**A:** A single endpoint (often OpenAI-compatible) in front of all providers: auth and API key management, per-team quotas and budgets, routing and fallbacks across providers, caching, PII redaction and guardrails, logging and tracing, cost attribution, model allow-lists, and prompt/response retention policies. Must be low-latency, highly available and support streaming.

---

### Q37. How would you design RAG to handle sources that contradict each other?

**A:** Attach authority, owner and effective-date metadata; rank by authority and recency; detect conflicts (multiple sources with different claims on the same entity); instruct the model to present both with dates and sources when it can't resolve them; give content owners a conflict report; and retire superseded documents.

---

### Q38. How do you plan capacity for an AI system?

**A:** Estimate peak QPS, input and output token distributions, and latency SLOs; benchmark tokens/s per GPU or replica at that SLO with your traffic shape; compute required replicas with headroom (1.5–2×) and redundancy; for APIs, check rate limits and negotiate capacity; model growth; and load-test before launch.

---

### Q39. Design a platform where each business can configure its own chatbot.

**A:** Per-tenant configuration (system prompt, persona, tools, knowledge base); ingestion pipeline per tenant into a partitioned vector store; strict tenant isolation in retrieval, caching and logs; shared model serving with optional per-tenant LoRA adapters; usage metering and quotas; a dashboard for analytics and conversation review; embeddable widget and APIs; guardrails configurable per tenant.

---

### Q40. Design a meeting summarizer that processes thousands of meetings a day.

**A:** Recording ingestion → queue → batch ASR with speaker diarization (GPU workers) → transcript cleanup → chunked summarization (map-reduce over long meetings) → extraction of decisions, action items and owners as structured output → delivery to calendar, email or chat → searchable archive with RAG. Async processing with SLAs (summary within N minutes); batch APIs to cut cost; consent and privacy controls. *Eval*: human ratings, action-item precision/recall.

---

### Q41. Design a notification system that ranks what to send instead of sending everything.

**A:** Event ingestion → features (user context, relationships, past engagement, urgency) → ranking model scoring relevance and urgency → policies (quiet hours, rate limits per user, bundling into digests) → channel selection (push, email, in-app) → feedback loop on opens and dismissals. LLMs can summarize bundles and classify urgency of free-text events. *Metrics*: engagement, opt-out rate, missed-critical-alert rate.

---

### Q42. Design anomaly detection for cloud infrastructure, with an AI assistant for on-call engineers.

**A:** Metrics, logs and traces streams → time-series anomaly detectors (seasonal baselines, statistical and ML models) → correlation across services using the dependency graph → alert deduplication → LLM agent summarizes incidents, queries logs, suggests root causes and runbook steps → on-call review. *Hard parts*: alert fatigue (precision), seasonality, cold start for new services. *Metrics*: precision, time to detect, time to resolve.

---

### Q43. Design document processing for a bank or other financial institution.

**A:** Secure ingestion (encryption, private deployment or approved cloud) → classification → OCR/VLM parsing → schema extraction with validation rules → cross-checks against core systems → human review for low confidence and high-value items → audit trail of every extraction and decision → retention policies. Compliance: model risk management documentation, explainability, access controls. *Metrics*: accuracy per field, straight-through rate, processing time.

---

### Q44. Design a dynamic pricing engine.

**A:** Demand forecasting models (features: history, seasonality, competitor prices, inventory, events) → price elasticity estimation → optimization under business constraints (margins, price floors and ceilings, fairness rules) → controlled experiments to measure impact → guardrails against extreme or discriminatory prices → human approval for large changes. LLMs assist with competitor data extraction and explanations, not the core optimization.

---

### Q45. Design resume screening for about 100K applications a week, with fairness in mind.

**A:** Parse resumes (layout-aware) → structured extraction (skills, experience) → match against job requirements with transparent criteria → rank and shortlist → human recruiters make decisions. Fairness: remove protected attributes and proxies, audit outcomes across groups (adverse impact ratios), document the model, comply with hiring laws (NYC Local Law 144, EU AI Act high-risk). Batch processing for throughput; candidate explanations and appeal path.

---

### Q46. Design a voice assistant like a smart speaker.

**A:** Wake word detection on device → streaming ASR → NLU/LLM with tools (smart home, calendar, search) → response generation → TTS. Hybrid on-device/cloud for privacy and latency; context and memory per user; voice identification for personalization; barge-in support. *Metrics*: latency, wake-word false accept/reject, task success. (See also question 1.)

---

### Q47. Design a system where multiple agents collaborate on long tasks.

**A:** Orchestrator decomposes the task into a dependency graph → assigns subtasks to specialist agents with scoped tools → shared state store (blackboard) with typed artifacts → parallel execution where independent → verification agent checks outputs → human approval at gates → durable execution with checkpoints and retries. Observability: per-agent traces, cost, failures. Guard against error propagation with validation between steps.

---

### Q48. Design real-time transcription for many concurrent audio streams.

**A:** Clients stream audio over WebSocket/WebRTC → load balancer with sticky sessions → streaming ASR workers on GPUs (batching many streams per GPU) → partial and final transcripts pushed back → optional diarization, punctuation and translation → storage. Autoscale on active streams; handle reconnects with buffering; monitor latency and word error rate per language.

---

### Q49. Design moderation for live video streams.

**A:** Sample frames and audio segments every few seconds → fast classifiers (nudity, violence, weapons; ASR + text toxicity) → risk scoring with stream context → escalate to more expensive models or human moderators → actions (blur, warning, cut stream) within seconds. Prioritize by audience size and risk; handle scale with GPU batching; feedback loop from human decisions. *Metrics*: time to action, precision/recall, reviewer load.

---
