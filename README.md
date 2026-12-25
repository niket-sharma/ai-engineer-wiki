# AI Engineer Wiki

[![CI](https://github.com/niket-sharma/ai-engineer-wiki/actions/workflows/ci.yml/badge.svg)](https://github.com/niket-sharma/ai-engineer-wiki/actions/workflows/ci.yml)
[![Docs](https://github.com/niket-sharma/ai-engineer-wiki/actions/workflows/docs.yml/badge.svg)](https://niket-sharma.github.io/ai-engineer-wiki/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Content License: CC BY 4.0](https://img.shields.io/badge/Content-CC%20BY%204.0-lightgrey.svg)](LICENSE-CONTENT)

An open **AI / LLM Engineering Interview Revision Guide**, interlinked concept wiki, and **adaptive Elo-based mock-interview agent** — built on the LLM Wiki pattern (*compile once, query fast, compound over time*).

---

## 📖 Start Here

Browse the **[Live Docs Site](https://niket-sharma.github.io/ai-engineer-wiki/)** (dark mode, MathJax equations, topic tag hub, collapsible flashcards) or jump directly into GitHub Markdown:

| Goal | Jump right in |
|---|---|
| **🧭 Choose a study track** | [Revision Guide Hub](wiki/guide/index.md) — role tracks, timelines, Mermaid roadmap |
| **⚡ Night before (45 min)** | [Formula & Numbers Cheat Sheet](wiki/guide/guide-17-cheat-sheet.md) · [80 Rapid-Fire Flashcards](wiki/guide/guide-18-rapid-fire-qa.md) · [STAR Stories](wiki/guide/guide-19-behavioral-study-plan.md#sec-19-1) |
| **📅 4-week / 2-week plan** | [Structured Study Plans](wiki/guide/guide-19-behavioral-study-plan.md#sec-19-4) |
| **🎯 595-question practice bank** | [Practice Question Bank Hub](wiki/guide/practice/index.md) — 14 topic banks with collapsible active-recall answers |
| **💻 Coding drills from memory** | [14 Coding Drills](wiki/guide/guide-16-coding-drills.md) · [32 Hands-On Coding Prompts](wiki/guide/practice/practice-13-coding.md) |
| **🏗️ LLM system design** | [45-Min Design Framework & 4 Walkthroughs](wiki/guide/guide-15-system-design.md) · [49 Design Prompts](wiki/guide/practice/practice-12-design-rounds.md) |
| **📕 Printable / Offline PDF** | [Open 127-Page PDF in Browser](https://niket-sharma.github.io/ai-engineer-wiki/assets/LLM_Engineering_Interview_Guide.pdf) · [GitHub copy](wiki/assets/LLM_Engineering_Interview_Guide.pdf) |
| **📄 Single-file Markdown / Ctrl+F** | [`raw/guide/ai-engineering-interview-revision-guide.md`](raw/guide/ai-engineering-interview-revision-guide.md) |

---

## What's Inside

| Section | Count | What it gives you |
|---|---|---|
| **[Revision Guide](wiki/guide/index.md)** | 19 chapters + 14 practice banks | End-to-end interview prep: ML foundations, transformers, pretraining, RLHF/DPO/GRPO, PEFT, inference/serving, RAG, agents, evals, safety, LLMOps, reasoning/multimodal, system design, coding drills, cheat sheet, rapid-fire Q&A, behavioral prep |
| **[Concept Deep-Dives](wiki/index.md)** | 64 pages | Structured reference pages (`TL;DR · Intuition · Technical Detail · Tradeoffs · Connections`) two-way linked with the revision guide |
| **[System Design](wiki/system-design/)** | 8 pages | Production architectures for RAG pipelines, LLM serving infra, search, recommendations, embeddings, and ML platforms |
| **[Q&A Banks](wiki/qa/)** | 22 banks (675+ imported + hand-written Qs) | L1/L2/L3 questions that power offline (`--no-llm`) and adaptive mock interviews |
| **[Cheatsheets](wiki/cheatsheets/)** | 3 pages | [Math & Notation](wiki/cheatsheets/math-and-notation.md) · [Complexity Guide](wiki/cheatsheets/complexity-guide.md) · [Acronyms](wiki/cheatsheets/acronyms.md) |

---

## 🤖 Adaptive Mock-Interview Agent

The wiki pairs with an **adaptive mock-interview and self-maintenance agent** (`agent/`):

```text
  WIKI (guide + concepts + 675+ Q&A)
      │ questions + rubrics            ▲ new Q&A, page updates, PRs
      ▼                                │
  INTERVIEWER ──transcript──▶ ASSESS + REPORT (Elo ratings + guide revision links)
      ▲                                │ weakness report + maintenance queue
      │ Elo difficulty band            ▼
      └────────────────────── MAINTAINER (weekly arXiv/blog watcher → draft PRs)
```

### Run your first mock interview

**Offline (no API key needed — draws from `wiki/qa/`):**

```bash
cd agent && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python cli.py interview --topic kv-cache --no-llm --questions 5
```

**With OpenAI (adaptive follow-ups + rubric grading + Elo updates):**

```bash
export OPENAI_API_KEY="your_key_here"
python cli.py interview --topic rag --style drill --questions 5
python cli.py assess          # writes scored report + guide revision links to wiki/reports/
```

**Web UI (Chat / Interview / History tabs):**

```bash
make ui   # opens http://localhost:8501
```

See **[docs/agent.md](docs/agent.md)** for the full CLI reference, Elo difficulty mechanics, Streamlit UI guide, and weekly maintainer workflow.

---

## Repository Layout

```text
wiki/                 Compiled knowledge base (MkDocs source)
  guide/              AI / LLM Engineering Revision Guide (19 chapters + 14 practice banks)
  concepts/           Deep-dive concept pages (two-way linked with guide/)
  system-design/      System design walkthroughs
  qa/                 L1/L2/L3 question banks powering the interview agent
  cheatsheets/        Quick-reference sheets
  reports/            Local interview weakness reports (excluded from public site)
raw/                  Immutable source material (+ raw/guide/, raw/interviews/, raw/auto/)
state/                Git-versioned Elo ratings & maintenance queue
agent/                Interview, assess, maintain, chat REPL, and Streamlit UI
scripts/              validate_wiki.py · wikilinks_to_md.py · import_guide.py · import_question_bank.py · crosslink.py
docs/                 Agent documentation (docs/agent.md) & design specs (docs/dev/)
tests/                Offline pytest suite (all LLM calls faked)
```

---

## Contributing & Licenses

- Contributions, corrections, and stub expansions are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AGENTS.md](AGENTS.md)**.
- Sources and attributions are documented in **[CREDITS.md](CREDITS.md)**.
- **Dual License:** Code (`agent/`, `scripts/`, `tests/`) is licensed under **[MIT](LICENSE)**. Written content (`wiki/`, `raw/guide/`) is licensed under **[CC BY 4.0](LICENSE-CONTENT)**.
