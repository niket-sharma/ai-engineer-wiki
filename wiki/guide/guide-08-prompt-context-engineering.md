---
title: "Part 8 — Prompt Engineering & Context Engineering"
aliases: []
tags: [guide, prompting, context-engineering]
related: ["[[chain-of-thought]]", "[[prompt-engineering]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 8 — Prompt Engineering & Context Engineering

> **⏱ ~3 min read** · **Practice:** [Prompting and Context (31 Qs)](practice/practice-02-prompting-context.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-8-1"></a>
## 8.1 Principles that hold across models

- **Be explicit**: task, audience, constraints, output format, length. Say what *to* do rather than only what not to do.
- **Give context and the reason** behind constraints; models generalize better from intent than from bare rules.
- **Few-shot examples**: diverse, representative, consistently formatted. Examples are strong signals, so the model copies their quirks.
- **Structure the prompt**: delimit sections (XML tags or Markdown headers) for instructions, documents, examples, and the question. Put long documents first and the question last.
- **Role / system prompt**: sets persona, policies, tool rules.
- **Chain-of-thought**: ask for reasoning before the answer for multi-step problems ("think step by step", or a scratchpad section). Reasoning models do this natively; for them, describe the goal rather than prescribing steps.
- **Prefill / output priming**: start the assistant turn (e.g. with `{`) to force a format, where the API allows it.
- **Decompose**: prompt chaining (extract → analyze → write) beats one giant prompt; each step is testable.
- **Ask for citations/quotes** from provided documents to ground answers and reduce hallucination; allow "I don't know".

<!-- crosslink:start -->
**Deep dives:** [[chain-of-thought]] · [[prompt-engineering]]
<!-- crosslink:end -->

<a id="sec-8-2"></a>
## 8.2 Context engineering (the broader discipline)

The prompt is now a *context window* assembled at runtime: system prompt + tool definitions + retrieved docs + memory + conversation history + tool results.

- **Budget the window**: what earns its tokens? Irrelevant context degrades accuracy ("context rot") and costs money.
- **Order matters**: stable content first (for prefix caching), volatile content last.
- **Compaction**: summarize old turns or tool outputs; store details externally and retrieve on demand.
- **Just-in-time retrieval**: give the agent tools to fetch information instead of pre-loading everything.

<!-- crosslink:start -->
**Deep dives:** [[prompt-engineering]]
<!-- crosslink:end -->

<a id="sec-8-3"></a>
## 8.3 Prompting techniques catalog

| Technique | One-liner |
|---|---|
| Zero-shot / few-shot | Instructions only / with examples |
| Chain-of-thought (CoT) | Reason before answering |
| Self-consistency | Sample N CoTs, majority vote |
| Tree-of-thoughts | Search over partial reasoning states |
| ReAct | Interleave Thought → Action (tool) → Observation |
| Reflexion / self-critique | Critique own output, revise |
| Least-to-most | Solve sub-problems in increasing difficulty |
| Step-back prompting | Ask a more general question first |
| Generated knowledge | Have the model write relevant facts first |
| Program-of-thought | Write code to compute the answer |

<!-- crosslink:start -->
**Deep dives:** [[prompt-engineering]]
<!-- crosslink:end -->

<a id="sec-8-4"></a>
## 8.4 Prompt management in production

- Version prompts like code; review changes; keep a changelog.
- Every prompt change runs against an **eval set** (regression tests) before release.
- Template variables, never string-concatenate untrusted input into instructions without delimiting.
- Prompts are model-specific: re-tune when switching models or versions.
- Automatic prompt optimization exists (DSPy, OPRO-style search) when you have a metric and a dataset.

<!-- crosslink:start -->
**Deep dives:** [[prompt-engineering]]
<!-- crosslink:end -->

---

[← Part 7](guide-07-inference-serving.md) · [Guide Hub](index.md) · [Part 9 →](guide-09-rag.md)
