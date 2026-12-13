---
title: "Part 19 — Behavioral Prep & Study Plan"
aliases: []
tags: [guide, behavioral, study-plan]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 19 — Behavioral Prep & Study Plan

> **⏱ ~3 min read** · **Practice:** [Judgment and Behavioral (22 Qs)](practice/practice-14-judgment-behavioral.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-19-1"></a>
## 19.1 Stories to prepare (STAR: Situation, Task, Action, Result)

Prepare 6–8 stories that you can adapt:

1. **A system you shipped end-to-end** (architecture, your decisions, metrics moved).
2. **A time evaluation changed your direction** (data showed your intuition was wrong).
3. **A production incident** you debugged (hallucination spike, latency regression, cost blow-up).
4. **A trade-off under constraints** (quality vs latency vs cost; build vs buy).
5. **Disagreement with a stakeholder** resolved with data.
6. **Leading without authority / mentoring.**
7. **A failure and what you changed afterwards.**
8. **Translating research into product** (reading a paper → prototype → measured impact).

**Quantify everything**: "reduced p95 latency from 6 s to 2.1 s", "raised answer faithfulness from 78% to 93% on a 400-question eval set", "cut cost per query by 60% via routing and caching".

<a id="sec-19-2"></a>
## 19.2 Questions to ask interviewers

- How do you evaluate model and prompt changes before shipping?
- What does the data flywheel look like: how do production failures become improvements?
- Build vs buy on models: API, open weights, or own training?
- Biggest current technical bottleneck: quality, latency, cost, or reliability?
- How are research and product engineering split on the team?

<a id="sec-19-3"></a>
## 19.3 Role flavors and what to emphasize

| Role | Emphasize |
|---|---|
| Applied AI / LLM engineer | RAG, agents, evals, prompting, production reliability, system design |
| ML / research engineer | Training, distributed systems, post-training, scaling, experiments |
| Inference / ML systems engineer | GPU performance, kernels, serving engines, quantization, profiling |
| AI platform / MLOps | Infrastructure, pipelines, observability, cost, multi-tenant serving |
| Forward-deployed / solutions | Customer problem framing, rapid prototyping, communication, evals |

<a id="sec-19-4"></a>
## 19.4 Four-week study plan

| Week | Focus | Deliverables |
|---|---|---|
| 1 | Parts 1–4: foundations, transformers, tokenization, pretraining | Implement attention + a transformer block from memory; do 3 parameter/FLOP/memory estimates |
| 2 | Parts 5–7: post-training, PEFT, inference | Fine-tune a small model with LoRA; serve it with vLLM; measure TTFT/TPOT vs batch size |
| 3 | Parts 8–13: prompting, RAG, agents, evals, safety, LLMOps | Build a RAG app with hybrid search + reranker + an eval set with a validated LLM judge; add a tool-using agent |
| 4 | Parts 15–19: system design, coding, Q&A, behavioral | 4 timed mock system designs; daily coding drills; STAR stories written and rehearsed |

**Two-week compressed plan:** days 1–4 Parts 2, 4, 7 (transformers, scale, inference); days 5–8 Parts 9–11 (RAG, agents, evals); days 9–11 system design mocks; days 12–14 coding drills, Q&A bank, behavioral.

**Night before:** Part 17 (cheat sheet) + Part 18 (Q&A bank) + your STAR stories. Sleep.

<a id="sec-19-5"></a>
## 19.5 Primary sources worth skimming

- *Attention Is All You Need* (Vaswani et al., 2017)
- GPT-2 / GPT-3 papers (*Language Models are Few-Shot Learners*, 2020)
- *Scaling Laws for Neural Language Models* (Kaplan et al., 2020); *Training Compute-Optimal LLMs* (Hoffmann et al., 2022)
- *RoFormer* (RoPE, Su et al.); *GQA* (Ainslie et al., 2023)
- *FlashAttention* 1/2/3 (Dao et al.)
- *Training language models to follow instructions with human feedback* (InstructGPT, 2022)
- *Constitutional AI* (Bai et al., 2022)
- *Direct Preference Optimization* (Rafailov et al., 2023)
- *DeepSeekMath* (GRPO) and *DeepSeek-R1* reports
- *LoRA* (Hu et al., 2021); *QLoRA* (Dettmers et al., 2023)
- *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM, 2023)
- *Fast Inference from Transformers via Speculative Decoding* (Leviathan et al., 2023)
- *Retrieval-Augmented Generation* (Lewis et al., 2020); *Lost in the Middle* (Liu et al., 2023)
- *ReAct* (Yao et al., 2022); Anthropic's *Building Effective Agents* (2024)
- LLaMA 1/2/3 technical reports (practical architecture and data decisions)
- Andrej Karpathy's *nanoGPT* and "Let's build GPT" walkthroughs (for the coding drills)

> The field moves fast. Before each interview, spend 30 minutes on the company's recent model releases, engineering blog posts, and the papers their team has published.

---

[← Part 18](guide-18-rapid-fire-qa.md) · [Guide Hub](index.md) · [Practice Bank →](practice/index.md)
