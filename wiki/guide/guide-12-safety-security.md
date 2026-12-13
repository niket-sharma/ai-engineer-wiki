---
title: "Part 12 — Safety, Security & Responsible AI"
aliases: []
tags: [guide, safety, security]
related: ["[[interpretability]]", "[[prompt-injection]]", "[[safety-and-guardrails]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 12 — Safety, Security & Responsible AI

> **⏱ ~3 min read** · **Practice:** [Safety, Privacy and Governance (46 Qs)](practice/practice-10-safety-governance.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-12-1"></a>
## 12.1 Threat model for LLM applications (OWASP LLM Top 10 themes)

| Risk | Description | Mitigations |
|---|---|---|
| **Prompt injection** (direct) | User crafts input to override instructions | Instruction hierarchy, input classifiers, robust system prompts, output filtering |
| **Indirect prompt injection** | Malicious instructions hidden in retrieved docs, web pages, emails, tool results | Treat external content as data; delimit; least-privilege tools; human confirmation for side effects; separate "privileged" and "quarantined" LLMs (dual-LLM pattern) |
| Sensitive data disclosure | PII or secrets leak via outputs or training | PII redaction, ACL-aware retrieval, no secrets in prompts, output scanning |
| Insecure output handling | LLM output executed as code/SQL/HTML | Treat output as untrusted: sanitize, parameterize, sandbox |
| Excessive agency | Agent has more permissions than needed | Scoped credentials, allow-lists, rate limits, approvals |
| Data / model poisoning | Tampered training or RAG data | Provenance, data validation, signed sources |
| Supply chain | Malicious models, packages, MCP servers | Pin versions, scan, trusted registries |
| System prompt leakage | Extraction of instructions | Don't put secrets in prompts; assume the prompt is public |
| Misinformation / overreliance | Confident wrong answers | Citations, uncertainty, UX that encourages verification |
| Unbounded consumption | Cost/DoS via long inputs or loops | Quotas, max tokens, timeouts, budgets |

**Key insight:** there is no complete fix for prompt injection today. Design systems so that a successful injection has limited blast radius.

<!-- crosslink:start -->
**Deep dives:** [[prompt-injection]]
<!-- crosslink:end -->

<a id="sec-12-2"></a>
## 12.2 Jailbreaks

- Techniques: role-play/persona ("DAN"), hypothetical framing, obfuscation (base64, other languages, leetspeak), many-shot jailbreaking (long contexts full of fake compliant examples), adversarial suffixes (GCG), multi-turn escalation ("crescendo").
- Defenses: safety training (RLHF/CAI), input and output classifiers (e.g. Llama Guard–style, constitutional classifiers), refusal training on adversarial data, monitoring and rate-limiting, red-teaming programs.

<!-- crosslink:start -->
**Deep dives:** [[prompt-injection]]
<!-- crosslink:end -->

<a id="sec-12-3"></a>
## 12.3 Guardrails architecture

```
input → [PII redaction] → [policy/injection classifier] → LLM
      → [output validators: schema, toxicity, PII, grounding, policy] → user
```

Tools: NeMo Guardrails, Guardrails AI, Llama Guard, provider moderation endpoints, custom classifiers. Balance false positives (over-refusal hurts UX) against false negatives.

<!-- crosslink:start -->
**Deep dives:** [[safety-and-guardrails]]
<!-- crosslink:end -->

<a id="sec-12-4"></a>
## 12.4 Alignment concepts to know

- **HHH**: helpful, honest, harmless.
- **Outer vs inner alignment**: specifying the right objective vs the model actually learning it.
- **Reward hacking / specification gaming**, **sycophancy**, **deceptive behavior** evaluations.
- **Scalable oversight**: how humans supervise models smarter than them (debate, recursive reward modeling, AI-assisted evaluation).
- **Interpretability**: probing, attribution, mechanistic interpretability (circuits, induction heads), sparse autoencoders to find monosemantic features.
- **Responsible scaling policies / frontier safety frameworks**: capability thresholds trigger stronger safeguards.

<!-- crosslink:start -->
**Deep dives:** [[interpretability]]
<!-- crosslink:end -->

<a id="sec-12-5"></a>
## 12.5 Responsible AI in practice

- Bias and fairness testing across demographic groups; representational harms.
- Privacy: data minimization, retention policies, GDPR/CCPA rights (deletion is easier with RAG than with fine-tuned weights).
- Regulation awareness: EU AI Act (risk tiers, obligations for general-purpose AI models), sector rules (finance, health).
- Transparency: model cards, system cards, disclosure that users are talking to AI.

<!-- crosslink:start -->
**Deep dives:** [[safety-and-guardrails]]
<!-- crosslink:end -->

---

[← Part 11](guide-11-evaluation.md) · [Guide Hub](index.md) · [Part 13 →](guide-13-llmops.md)
