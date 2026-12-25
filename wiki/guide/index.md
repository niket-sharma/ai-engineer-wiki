---
title: "AI / LLM Engineering — Interview Revision Guide"
aliases: []
tags: [guide, interview-prep, hub]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# AI / LLM Engineering — Interview Revision Guide

> **Structured for fast revision and active recall:** 19 topic chapters (~71 min total reading), **80 rapid-fire flashcards**, **14 coding drills**, and **595 practice interview questions** with collapsible answers.
>
> Prefer one file for `Ctrl+F`, offline reading, or printing? Open the **[127-page PDF](../assets/LLM_Engineering_Interview_Guide.pdf)** or view the canonical Markdown source at [`raw/guide/ai-engineering-interview-revision-guide.md`](https://github.com/niket-sharma/ai-engineer-wiki/blob/main/raw/guide/ai-engineering-interview-revision-guide.md).

---

## Choose Your Study Track

### By time left before your interview

| Time left | Start here | Goal |
|---|---|---|
| **⚡ Night before (45 min)** | [Part 17 Cheat Sheet](guide-17-cheat-sheet.md) → [Part 18 Rapid-Fire Q&A](guide-18-rapid-fire-qa.md) → [Part 19.1 STAR Stories](guide-19-behavioral-study-plan.md#sec-19-1) | Refresh core formulas, numbers, and crisp 30-second answers |
| **🗓️ 2-week sprint** | Days 1–4: [Parts 2](guide-02-transformers.md), [4](guide-04-pretraining.md), [7](guide-07-inference-serving.md) · Days 5–8: [Parts 9](guide-09-rag.md)–[11](guide-11-evaluation.md) · Days 9–14: [Parts 15](guide-15-system-design.md)–[19](guide-19-behavioral-study-plan.md) | High-ROI depth on core architecture, RAG/agents, and design |
| **📅 4-week full prep** | Follow the [Four-Week Study Plan](guide-19-behavioral-study-plan.md#sec-19-4) + 1 [Practice Bank](practice/index.md) section per day | End-to-end mastery + daily active-recall drills |

### By target role

| Role | High-priority chapters | Matching practice banks |
|---|---|---|
| **Applied AI / LLM Engineer** | [8 Prompt/Context](guide-08-prompt-context-engineering.md) · [9 RAG](guide-09-rag.md) · [10 Agents](guide-10-agents.md) · [11 Eval](guide-11-evaluation.md) · [13 LLMOps](guide-13-llmops.md) · [15 System Design](guide-15-system-design.md) | [RAG](practice/practice-05-rag-retrieval.md) · [Agents](practice/practice-07-agents-tool-use.md) · [Eval](practice/practice-09-evaluation.md) · [Design](practice/practice-12-design-rounds.md) |
| **ML / Research Engineer** | [1 ML Foundations](guide-01-ml-foundations.md) · [2 Transformers](guide-02-transformers.md) · [4 Pretraining](guide-04-pretraining.md) · [5 Post-training](guide-05-post-training.md) · [6 PEFT](guide-06-peft.md) · [14 Reasoning](guide-14-reasoning-multimodal.md) | [Core LLM](practice/practice-01-core-llm.md) · [Fine-Tuning](practice/practice-03-fine-tuning-alignment.md) · [Coding](practice/practice-13-coding.md) |
| **Inference / ML Systems Engineer** | [2 Transformers](guide-02-transformers.md) · [4 Pretraining](guide-04-pretraining.md) · [7 Inference & Serving](guide-07-inference-serving.md) · [13 LLMOps](guide-13-llmops.md) · [15.5 Inference Platform](guide-15-system-design.md#sec-15-5) | [Inference & Scale](practice/practice-04-inference-serving.md) · [Production](practice/practice-11-production-llmops.md) |
| **AI Platform / MLOps** | [7 Inference](guide-07-inference-serving.md) · [11 Eval](guide-11-evaluation.md) · [12 Safety](guide-12-safety-security.md) · [13 LLMOps](guide-13-llmops.md) · [15 System Design](guide-15-system-design.md) | [Production](practice/practice-11-production-llmops.md) · [Safety](practice/practice-10-safety-governance.md) · [Design](practice/practice-12-design-rounds.md) |
| **Forward-Deployed / Solutions** | [8 Prompting](guide-08-prompt-context-engineering.md) · [9 RAG](guide-09-rag.md) · [10 Agents](guide-10-agents.md) · [11 Eval](guide-11-evaluation.md) · [19 Behavioral](guide-19-behavioral-study-plan.md) | [Prompting](practice/practice-02-prompting-context.md) · [RAG](practice/practice-05-rag-retrieval.md) · [Judgment](practice/practice-14-judgment-behavioral.md) |

### By interview round

- **Theory & Fundamentals:** [Parts 1–7](guide-01-ml-foundations.md) + [Part 18 Rapid-Fire Q&A](guide-18-rapid-fire-qa.md)
- **Hands-On Coding:** [Part 16 Coding Drills](guide-16-coding-drills.md) (try from memory, then expand) + [20.13 Hands-On Coding](practice/practice-13-coding.md)
- **LLM System Design:** [Part 15 System Design Walkthroughs](guide-15-system-design.md) + [20.12 Design Rounds](practice/practice-12-design-rounds.md)
- **Behavioral & Judgment:** [Part 19 Behavioral Prep](guide-19-behavioral-study-plan.md) + [20.14 Judgment & Behavioral](practice/practice-14-judgment-behavioral.md)

---

## Study Roadmap

```mermaid
flowchart LR
    F["1-3 Foundations: ML, Transformers, Embeddings"] --> T["4-6 Training: Pretraining, RLHF/GRPO, PEFT"]
    F --> I["7 Inference & Serving: KV Cache, Quantization, vLLM"]
    F --> A["8-10 Applied LLM: Prompting, RAG, Agents"]
    T --> P["11-14 Production & Frontier: Eval, Safety, LLMOps, Reasoning"]
    I --> P
    A --> P
    P --> R["15-19 Interview Rounds: System Design, Coding, Cheat Sheet, Rapid-Fire"]
    R --> Q["20 Practice Bank: 595 Active-Recall Questions"]
```

---

## All Chapters

| # | Chapter | Read time | Matching Practice Bank |
|---|---|---|---|
| 1 | [ML & Deep Learning Foundations](guide-01-ml-foundations.md) | ~3 min | [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) |
| 2 | [Transformers in Depth](guide-02-transformers.md) | ~5 min | [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) |
| 3 | [Tokenization & Embeddings](guide-03-tokenization-embeddings.md) | ~2 min | [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) · [Embeddings and Vector Search (26 Qs)](practice/practice-06-embeddings-vector-search.md) |
| 4 | [Pretraining at Scale](guide-04-pretraining.md) | ~4 min | [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) · [Serving Hardware and Scale (36 Qs)](practice/practice-04-inference-serving.md) |
| 5 | [Post-training: SFT, RLHF, DPO, GRPO](guide-05-post-training.md) | ~4 min | [Fine-Tuning and Alignment (33 Qs)](practice/practice-03-fine-tuning-alignment.md) |
| 6 | [Parameter-Efficient Fine-Tuning (PEFT)](guide-06-peft.md) | ~3 min | [Fine-Tuning and Alignment (33 Qs)](practice/practice-03-fine-tuning-alignment.md) |
| 7 | [Inference, Decoding & Serving](guide-07-inference-serving.md) | ~5 min | [Serving Hardware and Scale (36 Qs)](practice/practice-04-inference-serving.md) |
| 8 | [Prompt & Context Engineering](guide-08-prompt-context-engineering.md) | ~3 min | [Prompting and Context (31 Qs)](practice/practice-02-prompting-context.md) |
| 9 | [Retrieval-Augmented Generation (RAG)](guide-09-rag.md) | ~5 min | [Retrieval and RAG (43 Qs)](practice/practice-05-rag-retrieval.md) · [Embeddings and Vector Search (26 Qs)](practice/practice-06-embeddings-vector-search.md) |
| 10 | [LLM Agents & Tool Use](guide-10-agents.md) | ~4 min | [Agents and Tool Use (54 Qs)](practice/practice-07-agents-tool-use.md) |
| 11 | [Evaluation](guide-11-evaluation.md) | ~3 min | [Measuring Quality (36 Qs)](practice/practice-09-evaluation.md) |
| 12 | [Safety, Security & Responsible AI](guide-12-safety-security.md) | ~3 min | [Safety, Privacy and Governance (46 Qs)](practice/practice-10-safety-governance.md) |
| 13 | [LLMOps & Production Engineering](guide-13-llmops.md) | ~2 min | [Running LLMs in Production (53 Qs)](practice/practice-11-production-llmops.md) |
| 14 | [Reasoning Models & Multimodality](guide-14-reasoning-multimodal.md) | ~2 min | [Vision, Speech and Multimodal (51 Qs)](practice/practice-08-multimodal-voice.md) |
| 15 | [LLM System Design Interviews](guide-15-system-design.md) | ~6 min | [Design Rounds (49 Qs)](practice/practice-12-design-rounds.md) |
| 16 | [Coding Drills](guide-16-coding-drills.md) | ~5 min | [Hands-On Coding (32 Qs)](practice/practice-13-coding.md) |
| 17 | [Formula & Numbers Cheat Sheet](guide-17-cheat-sheet.md) | ~2 min | — |
| 18 | [Rapid-Fire Q&A Bank (80 Questions)](guide-18-rapid-fire-qa.md) | ~7 min | — |
| 19 | [Behavioral Prep & Study Plan](guide-19-behavioral-study-plan.md) | ~3 min | [Judgment and Behavioral (22 Qs)](practice/practice-14-judgment-behavioral.md) |

---

## Practice Question Bank (595 Questions)

Jump to the **[Practice Question Bank Hub](practice/index.md)** to drill all 14 topic areas with collapsible active-recall answers, or run an offline mock interview via the CLI:

```bash
cd agent && python cli.py interview --topic rag --no-llm --questions 5
```
