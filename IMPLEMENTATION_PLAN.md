# ai-engineer-wiki — Implementation Plan

> **Goal:** fix CI & wiki tooling bugs, publish an accessible docs site, bring the *AI / LLM Engineering Interview Revision Guide* into the repo as an interactive, goal-oriented front door, turn its 595-question + 80 rapid-fire banks into interview-agent fuel, wire two-way revision links, and fill the 53 stub pages.
>
> **Written for any coding harness** (Claude Code, Codex CLI, Cursor, Aider, Copilot agent, Antigravity, …). Each phase is self-contained, ends in one commit/PR, and has a machine-checkable *Definition of done*.
>
> Baseline audited: 2026-12-13, commit `5cbac71`.

---

## How to use this plan with a coding agent

1. Keep this file at the repo root as `IMPLEMENTATION_PLAN.md`.
2. Copy the revision guide to `raw/guide/ai-engineering-interview-revision-guide.md` (canonical immutable source in `raw/`).
3. Do **Phase 0 first**. It creates `AGENTS.md`, which most harnesses read automatically. For Claude Code, also run `ln -s AGENTS.md CLAUDE.md` locally (`CLAUDE.md` is gitignored).
4. For each phase, work on a feature branch (never push directly to `main`).
5. Run every command under that phase's **Definition of done** before moving to the next phase.

### Kickoff prompt (paste into any harness)

```text
Read AGENTS.md and IMPLEMENTATION_PLAN.md. Implement Phase <N> only.
Work on branch phase-<N>-<short-name>. Follow the tasks in order.
Before you finish, run every command under that phase's "Definition of done"
and paste the output. Do not start the next phase. Do not push to main.
If a task is ambiguous, stop and list your questions instead of guessing.
```

### Phase overview

| Phase | Name | Size | Depends on |
|---|---|---|---|
| 0 | Repo hygiene, tooling bugfixes + green CI | S | — |
| 1 | Docs site deploys + math + accessibility UX | S | 0 |
| 2 | Import the revision guide (accessible multi-track hub + active recall) | M | 1 |
| 3 | Convert the 595-Q + 80 rapid-fire banks for the interview agent | M | 2 |
| 4 | Fill stub pages (batched, 5–8 PRs) | L | 2 |
| 5 | Two-way links: guide ↔ concept pages + ASSESS revision links | S | 2 |
| 6 | Front door: README, LICENSE, CREDITS, CONTRIBUTING, docs/agent.md | S | 2 |
| 7 | *(optional)* Multi-provider LLM support + Streamlit Study Guide tab | M | 0, 2 |
| 8 | *(optional)* Launch: v1.0 tag, repo About, discoverability | S | 1–6 |

---

## Ground rules (mirrored in `AGENTS.md` in Phase 0)

- **Never edit `raw/`.** It is immutable source material. Adding new files there is fine; changing existing ones is not (except `ASSESS` flipping `assessed: true` on transcripts in `raw/interviews/`).
- **Never edit `state/skill_ratings.json`.** Only the `ASSESS` step writes it.
- **Never push to `main`.** Work on branches and PRs.
- **Keep `skill.md` at the repo root.** It is a runtime system-prompt asset loaded by `agent/agent.py` and verified by `tests/test_state_seeds.py`.
- **Tests stay offline.** Fake every LLM and network call. No API keys in code, tests or CI logs.
- **Wiki page frontmatter schema** (enforced by `scripts/validate_wiki.py`). Required fields: `title, tags, related, sources, relevance, last_updated, status` (plus `aliases` recommended on concept/guide pages). `status` must be one of `current | outdated | stub`. `last_updated` must be `YYYY-MM-DD`.
- **Links between wiki pages** use `[[slug]]`, `[[slug|label]]`, or `[[slug#anchor]]`. Every non-index slug (file name without `.md`) must be unique across `wiki/`.
- **Concept-page house style**, in this section order: `TL;DR · Intuition · Technical Detail · Variants & Extensions · Tradeoffs · Practical Applications · Connections · Sources`.
- **Every non-trivial wiki write** appends an entry to `wiki/log.md` (`## [OP] YYYY-MM-DD HH:MM` format, matching `agent/wiki_tool.py`).
- **Before declaring done:** run `make lint && make test && make validate && make audit`.

---

## Phase 0 — Repo hygiene, tooling bugfixes + green CI

**Why:** `.gitignore` lists `scripts/`, so `scripts/validate_wiki.py` and `scripts/wikilinks_to_md.py` were never committed, breaking CI. Locally, `wikilinks_to_md.py` has cross-directory, `#anchor`, and code-fence bugs; `validate_wiki.py` and `wiki_tool.py` don't ignore code fences or strip `#anchor`/`|label`; 19 concept pages have corrupted `##  Angles` headings; 3 broken links trigger warnings; and `ruff check agent/` has 9 lint errors.

### Tasks

1. **Un-ignore and commit `scripts/`.** Remove `scripts/` from `.gitignore`.
2. **Fix `scripts/wikilinks_to_md.py`** (and add `tests/test_wikilinks_to_md.py`):
   - Use `os.path.relpath(target, source_path.parent)` (POSIX slashes) instead of `target.relative_to(source_path.parent)` so cross-directory links (e.g. `wiki/concepts/` → `wiki/guide/`) don't raise `ValueError`.
   - Support `[[slug#anchor]]` and `[[slug#anchor|label]]`, preserving `#anchor` on the generated Markdown link.
   - Ignore fenced code blocks (` ``` ` / `~~~`) and inline code (`` `...` ``) so Python syntax like `torch.tensor([[next_id]])` is never mangled.
   - Print a warning to stderr/stdout on unresolved links and render them as plain/bold text.
3. **Fix `scripts/validate_wiki.py`** (and extend `tests/test_validate_wiki.py`):
   - Keep existing `--base <ref>` **no-deletion** check (`check_no_deletion`) and `--strict` flag.
   - Ignore fenced code blocks and inline code when scanning for `[[...]]` links.
   - Add `"guide"` to `SCHEMA_DIRS` and scan with `rglob("*.md")` so `wiki/guide/` and `wiki/guide/practice/` are schema-checked.
   - Skip only root `wiki/index.md` and `wiki/log.md` (not subdirectory `index.md` files).
   - Add `check_no_placeholders(errors)`: flag `status: current` pages that still contain `<!-- to be filled -->`, `| ... | ... |`, or the stub template bullet `Common use cases and when to apply`.
4. **Fix `agent/wiki_tool.py`:**
   - Strip `#anchor` and `|label` in `_normalize_slug` and skip fenced code blocks in `_all_wiki_links` so `audit_wiki()` never reports valid anchored links or Python `[[...]]` as missing pages.
   - Include `"guide"` in `PREFERRED_WIKI_SUBDIR_ORDER` so `wiki_lookup` and `search_wiki` surface guide pages.
   - Only skip root `wiki/index.md` and `wiki/log.md` in `_iter_wiki_markdown()`, and count links from `wiki/index.md` (or exclude `index.md` files from orphan noise) cleanly.
   - Fix unused `page_slugs` variable (`F841`).
5. **Restore `skill.md`, remove junk, and tidy the root:**
   - Ensure `skill.md` is at the repo root (runtime asset for `agent/agent.py` and `tests/test_state_seeds.py`).
   - `git rm .env:Zone.Identifier` and add `*:Zone.Identifier` to `.gitignore`.
   - Move `plan.md`, `plan-enhancement.md`, and `interview-agent-spec.md` into `docs/dev/`, remove `plan.md` / `plan-enhancement.md` from `.gitignore`, and update doc path references.
6. **Fix pre-existing wiki hygiene issues:**
   - Fix all 19 corrupted `##  Angles` headings (restore to `## Interview Angles`) and double-space typos like `"dominant  topic"` in `wiki/concepts/`.
   - Fix the 3 existing broken links (`[[ensemble-methods]]`, `[[evaluation-metrics]]`, `[[sft]]`) by linking to existing pages (or noting them cleanly) so `validate_wiki.py` runs with **0 errors and 0 warnings**.
7. **Fix all 9 `ruff check agent/` errors** across `agent.py`, `app.py`, `fetch_sources.py`, `interview.py`, `maintain.py`, and `wiki_tool.py`.
8. **Create `AGENTS.md`** at the repo root containing the Ground rules, 8 Wiki Operations, and repo layout (preserving everything useful from `CLAUDE.md`).
9. **Merge CI workflows:** Combine overlapping `.github/workflows/ci.yml` and `test.yml` into a single `ci.yml` with `fetch-depth: 0` (required for `--base origin/<base_ref>`), running `lint → test → validate → audit`. Update the comment in `maintain.yml`.
10. **Pin Python version:** Add `.python-version` containing `3.11`.

### Definition of done

```bash
make lint && make test && make validate && make audit   # all exit 0
git ls-files scripts/                                   # shows validate_wiki.py and wikilinks_to_md.py
git ls-files | grep -c Zone                             # 0
```

---

## Phase 1 — Docs site deploys + math + accessibility UX

**Why:** `docs.yml` lacks write permission and `pymdown-extensions`; `mkdocs.yml` lacks MathJax, dark mode, tags hub, mobile table/math overflow styling, and explicit navigation; `wiki/index.md` contains Obsidian-only Dataview blocks; and personal `wiki/reports/` shouldn't be published publicly.

### Tasks

1. **`.github/workflows/docs.yml`:**
   - Add `permissions: contents: write`.
   - Install `mkdocs-material pymdown-extensions`.
   - Run `python scripts/wikilinks_to_md.py --no-backup` → `mkdocs build --strict` → `mkdocs gh-deploy --force`.
2. **`mkdocs.yml`:**
   - Set `site_url: https://niket-sharma.github.io/ai-engineer-wiki/`, `repo_url: https://github.com/niket-sharma/ai-engineer-wiki`, `repo_name: niket-sharma/ai-engineer-wiki`, `edit_uri: edit/main/wiki/`.
   - Theme features: `navigation.tabs`, `navigation.sections`, `navigation.indexes`, `navigation.instant`, `navigation.tracking`, `navigation.top`, `navigation.footer`, `toc.follow`, `search.suggest`, `search.highlight`, `search.share`, `content.code.copy` (remove `navigation.expand`).
   - Add light/dark palette toggle.
   - Plugins: `search` and `tags` (automatically creates a clickable topic hub across Guide, Concepts, System Design, and Q&A).
   - Add `exclude_docs` for `obsidian-dashboards.md` and `reports/`.
   - Markdown extensions: `admonition`, `attr_list`, `md_in_html`, `footnotes`, `tables`, `toc: {permalink: true}`, `pymdownx.details`, `pymdownx.highlight`, `pymdownx.inlinehilite`, `pymdownx.tabbed: {alternate_style: true}`, `pymdownx.arithmatex: {generic: true}`, and `pymdownx.superfences` with Mermaid custom fence support.
   - Add `wiki/javascripts/mathjax.js` + MathJax 3 `extra_javascript`, and `wiki/stylesheets/extra.css` (scrollable wide tables/equations on mobile, clean `<details>` flashcard styling, `@media print` auto-expanding `<details>` for PDF export).
   - Add explicit top-level `nav:` ordering: **Home**, **Guide**, **Concepts**, **System Design**, **Q&A**, **Cheatsheets**.
3. **`wiki/index.md` & dynamic stats:**
   - Move both Dataview blocks to `wiki/obsidian-dashboards.md` with a note that they render in Obsidian with Dataview.
   - Add `scripts/update_index_stats.py` and `make update-index` to recompute and update the `> Last audited: YYYY-MM-DD | Pages: N | Stubs: M` header line in `wiki/index.md`.
4. **Repo settings (manual, for the owner):** Settings → Pages → Source = `gh-pages` branch.

### Definition of done

```bash
python3 scripts/wikilinks_to_md.py --dry-run    # 0 unresolved-link warnings
make update-index
# Build with mkdocs build --strict on a temp copy (if mkdocs installed locally)
# Verify MathJax renders on ml-platform.md (or imported guide pages)
```

---

## Phase 2 — Import the revision guide (accessible multi-track hub + active recall)

**Input:** `raw/guide/ai-engineering-interview-revision-guide.md` (3,791 lines, Parts 1–20). Split and enriched with an **idempotent script**, never by hand.

### Target layout

```text
wiki/guide/
  index.md                          # Goal-oriented Start Here hub (time/role/round tracks + Mermaid map + parts table + single-file link)
  guide-01-ml-foundations.md
  guide-02-transformers.md
  guide-03-tokenization-embeddings.md
  guide-04-pretraining.md
  guide-05-post-training.md
  guide-06-peft.md
  guide-07-inference-serving.md
  guide-08-prompt-context-engineering.md
  guide-09-rag.md
  guide-10-agents.md
  guide-11-evaluation.md
  guide-12-safety-security.md
  guide-13-llmops.md
  guide-14-reasoning-multimodal.md
  guide-15-system-design.md
  guide-16-coding-drills.md
  guide-17-cheat-sheet.md
  guide-18-rapid-fire-qa.md
  guide-19-behavioral-study-plan.md
  practice/
    index.md                        # Practice hub + Outcome School attribution note + question counts
    practice-01-core-llm.md … practice-14-judgment-behavioral.md
```

### Accessibility & script requirements (`scripts/import_guide.py`)

1. **Usage:** `python scripts/import_guide.py [raw/guide/ai-engineering-interview-revision-guide.md] [--dry-run]`.
2. **Fence-aware parsing:** Track ` ``` ` code fences so Python `#` comments inside code blocks (lines 1137, 3619) never trigger section splits.
3. **Anchors:** Insert `<a id="sec-N-M"></a>` before every numbered `## N.M` / `### N.M` heading, plus slug anchors on Part 18's unnumbered topic headings and `<a id="q-K"></a>` on Part 20 questions.
4. **Complete cross-reference rewriting:** Convert **all** `(→ ...)` forms into relative Markdown links (handling both `wiki/guide/` and `wiki/guide/practice/` with `../`):
   - Single section `(→ 7.3)`
   - En-dash ranges `(→ 2.1–2.3)`, `(→ 7.4–7.6)`
   - Multi-section lists `(→ 7.1, 16.6)`
   - Single and multi-part refs `(→ Part 9)`, `(→ Part 2, 5)`
   - Question refs `(→ 20.12 Q36)` → `practice/practice-12-design-rounds.md#q-36`
5. **Zero-JS active-recall flashcards (`<details><summary>`):**
   - **Part 18 (80 Rapid-Fire Q&A):** Wrap each answer in `<details><summary>Show answer</summary>…</details>`.
   - **Part 20 (`practice-01`…`practice-14`, 595 questions):** Wrap each answer (including code fences in `practice-13-coding.md`) in `<details><summary>Show answer</summary>…</details>`.
   - **Part 16 (Coding Drills):** Wrap each reference implementation code block in `<details><summary>Show reference implementation</summary>…</details>` so readers can try coding from memory first.
6. **Per-page study metadata bar & navigation:**
   - Top callout showing estimated reading time (from word count at ~220 wpm), matching practice bank link with question count, and role relevance.
   - Bottom `← Previous | Guide Home | Next →` footer.
7. **Goal-oriented `wiki/guide/index.md`:**
   - **⚡ Night Before (45 min)** track (Part 17 + Part 18 + §19.1)
   - **🎯 Role Tracks** (Applied AI / LLM, ML / Research, Inference / Systems, AI Platform / MLOps, Forward-Deployed — mapped from §19.3)
   - **📅 Timeline Plans** (4-Week, 2-Week, Weekend)
   - **🧪 By Round Type** (Theory, Coding Drills, System Design, Behavioral)
   - **Visual Mermaid study roadmap**
   - **Full Parts Table** with reading times and direct links to each part's practice quiz
   - **Single-file offline / Ctrl+F link** to `raw/guide/ai-engineering-interview-revision-guide.md`
8. **Full frontmatter & crosslink preservation:** Valid frontmatter on every generated page (`tags: [guide, ...]`, `sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]`, `status: current`), idempotent across runs, and preserves existing `<!-- crosslink:start -->` … `<!-- crosslink:end -->` blocks when re-run (or `make import-guide` chains `crosslink.py`).
9. **Tests:** Write `tests/test_import_guide.py` covering split count, fence safety, anchor insertion, all 5 `(→ ...)` ref patterns from both folders, `<details>` flashcard wrapping, frontmatter validity, and idempotence.
10. **Wire it in:** Add `## Revision Guide` at the top of `wiki/index.md`, put **Guide** first in `mkdocs.yml`, add `make import-guide`, and append to `wiki/log.md`.

### Definition of done

```bash
make import-guide && git diff --exit-code wiki/guide    # second run: zero diff
make test && make validate
grep -rn "(→" wiki/guide | wc -l                         # 0 unconverted refs
```

---

## Phase 3 — Convert the question bank for the interview agent

**Why:** `--no-llm` interviews draw from `wiki/qa/`. `agent/interview.py::parse_qa_bank` parses `## L1|L2|L3` headings with `### Qn. <question>` underneath, and `_qa_pages_for` matches via `tags`, `related`, and filename words.

### Mapping (Part 20 + Part 18 → `wiki/qa/`)

| Guide section | Output file in `wiki/qa/` |
|---|---|
| Part 18 Rapid-Fire Q&A (80 Qs) | `rapid-fire-qa.md` (all under `## L1`) |
| 20.1 Core LLM Concepts | `llm-core-concepts-qa.md` |
| 20.2 Prompting and Context | `prompting-context-qa.md` |
| 20.3 Fine-Tuning and Alignment | `fine-tuning-alignment-qa.md` |
| 20.4 Serving Hardware and Scale | `inference-serving-qa.md` |
| 20.5 Retrieval and RAG | `rag-retrieval-qa.md` |
| 20.6 Embeddings and Vector Search | `embeddings-vector-search-qa.md` |
| 20.7 Agents and Tool Use | `agents-tool-use-qa.md` |
| 20.8 Vision, Speech and Multimodal | `multimodal-voice-qa.md` |
| 20.9 Measuring Quality | `evaluation-qa.md` |
| 20.10 Safety, Privacy and Governance | `safety-governance-qa.md` |
| 20.11 Running LLMs in Production | `production-llmops-qa.md` |
| 20.12 Design Rounds | `design-rounds-qa.md` |
| 20.13 Hands-On Coding | `coding-qa.md` |
| 20.14 Judgment and Behavioral | `judgment-behavioral-qa.md` |

### Tasks

1. **Write `scripts/import_question_bank.py`**, reading directly from `raw/guide/ai-engineering-interview-revision-guide.md`:
   - Convert `**12. Question?**` + answer → `### Q12. Question?` + `**A:** answer` (keeping code fences intact in 20.13).
   - Also import Part 18's 80 rapid-fire Q&A into `wiki/qa/rapid-fire-qa.md` under `## L1`.
   - Assign Part 20 levels:
     - **L3:** starts with `Scenario:` or belongs to `20.12 Design Rounds`.
     - **L1:** starts with `What is / What does / What are / Name / Define`.
     - **L2:** everything else, including all of `20.13 Hands-On Coding`.
   - Group under `## L1`, `## L2`, `## L3`, preserving original question numbers.
   - Set rich `tags:` and `related:` frontmatter (including key concept slugs like `kv-cache`, `rag-systems`, `lora-qlora`, `grpo`, etc.) so `_qa_pages_for` matches reliably.
   - Convert `(→ ...)` refs into `[[guide-XX#sec-Y-Z]]` wikilinks.
   - **Dedupe:** skip questions with normalized token Jaccard ≥ 0.8 against the 7 existing human-written QA files (never modify existing files) and print a report.
   - Idempotent across runs.
2. **Write `tests/test_import_question_bank.py`:** Test level assignment, code fence preservation, dedupe, and verify `agent.interview.parse_qa_bank` parses the generated text cleanly.
3. **Check topic matching:** Confirm `--topic rag --no-llm` and `--topic kv-cache --no-llm` pull from the imported banks.
4. Add the 15 new QA files to `wiki/index.md` and `mkdocs.yml`, add `make import-qa`, and log to `wiki/log.md`.

### Definition of done

```bash
make import-qa && git diff --exit-code wiki/qa
make test && make validate
```

---

## Phase 4 — Fill the stub pages (batched)

**Why:** 53 pages are `status: stub` (49 contain `<!-- to be filled -->`). The guide covers ~38 of them; the rest map to sources already in `raw/`.

### Rules for every batch

- **At most 8 pages per PR**, staying under MAINTAIN's 12-page cap.
- Write each concept page in its own words (going deeper than the guide's revision bullets).
- Fill every house-style section (`Tradeoffs` with real rows; 3–5 follow-ups under `Practical Applications`).
- Set `sources:` to actual `raw/...` paths plus guide section anchor; set `status: current` and `last_updated: <today>`.
- Link only to existing pages (`[[...]]`). Append one entry to `wiki/log.md` per batch.

### Batches (53 stubs total)

| Batch | Pages (count) | Guide sections | `raw/` sources |
|---|---|---|---|
| 4a Inference | continuous-batching, paged-attention, speculative-decoding, quantization, tensor-parallelism, model-routing, cost-optimization, structured-output (8) | 7.1, 7.4, 7.5, 7.7, 4.5, 15.2, 20.4, 20.11 | `transformers/*` |
| 4b Training | distributed-training, mixed-precision-training, gradient-checkpointing, optimizers, learning-rate-schedules, interpretability (6) | 1.3, 4.4–4.6, 12.4, 17.4 | `rl-and-rlhf/*` |
| 4c RAG | chunking-strategies, hybrid-search, bm25-and-sparse-retrieval, query-rewriting, embedding-models, embedding-evaluation, rag-evaluation, agentic-rag (8) | 3.2, 9.3–9.7, 20.5, 20.6 | `rag-retrieval/*` |
| 4d Agents & prompting | agent-architectures, agent-memory, multi-agent-systems, function-calling, tool-use, agent-evaluation, prompt-engineering, chain-of-thought (8) | 8.1–8.4, 10.1–10.9, 14.1, 20.7 | `agents/*` |
| 4e Eval, safety, ops | llm-evaluation, offline-vs-online-eval, ab-testing, prompt-injection, safety-and-guardrails, observability-llm, model-monitoring (7) | 11.1–11.6, 12.1–12.3, 13.1–13.5, 20.9 | `statistics-and-ml/evaluation-metrics.md` |
| 4f System design | embedding-service-design, search-system-design, recommendation-system-design, ml-feature-pipeline-design (4) | 15.1, 15.7, 20.12 | `system-design/*` (flag `ml-feature-pipeline-design` for review) |
| 4g Classic ML & DSA | bayesian-methods, calibration, causal-inference, gradient-boosting, imbalanced-classification, feature-engineering, time-series, pytorch-internals (8) | — | `statistics-and-ml/*`, `coding-and-algos/python-ml-libraries.md` |
| 4h Algorithms | dynamic-programming, graph-algorithms, heap-patterns, two-pointers-sliding-window (4) | 16.14 | `coding-and-algos/leetcode-patterns.md` |

### Definition of done (per batch)

```bash
make validate     # includes check_no_placeholders
make audit        # stub count drops by the batch size
```

After Batch `4h`, `make audit` reports **0 stub pages**; run `make update-index`.

---

## Phase 5 — Two-way links (guide ↔ concepts) + ASSESS revision links

### Tasks

1. **Create `scripts/crosslink_map.yaml`** mapping every concept & system-design slug to its corresponding guide section IDs and practice section slug.
2. **Write `scripts/crosslink.py`:**
   - In each mapped concept/system-design page, insert/update a `> **Revise:** [[guide-07-inference-serving#sec-7-4]] · [[practice-04-inference-serving]]` callout right under `## TL;DR`, wrapped in `<!-- crosslink:start -->` … `<!-- crosslink:end -->`.
   - In each mapped guide page, insert/update a `**Deep dives:** [[continuous-batching]] · [[paged-attention]] …` block inside `<!-- crosslink:start -->` … `<!-- crosslink:end -->` and populate `related:` frontmatter.
   - Idempotent across runs; wire `make import-guide` to invoke `crosslink.py` automatically so re-imports never lose crosslinks.
3. **Close the ASSESS → Guide revision loop (`agent/assess.py`):**
   - When rendering a weakness report in `wiki/reports/`, look up weak concepts (score ≤ 2) in `scripts/crosslink_map.yaml` and include a **"Recommended Guide Revision"** section linking directly to `[[guide-XX#sec-Y-Z]]` and `[[practice-YY]]`.
4. Add `tests/test_crosslink.py` and `make crosslink`.

### Definition of done

```bash
make crosslink && git diff --exit-code   # second run clean
make test && make validate
```

---

## Phase 6 — The front door: README, LICENSE, CREDITS, CONTRIBUTING

### Tasks

1. **Restructure `README.md`** with study content first and the agent second:
   - Title + one-line pitch + badges (CI, Docs Site, License).
   - **📖 Start Here** quick-entry table: *Docs Site* · *Night Before (45 min)* · *Role Tracks* · *4-Week Plan* · *595-Q Practice Bank* · *Single-File Offline Guide*.
   - **What's inside** summary table with counts.
   - **🤖 Adaptive Mock-Interview Agent** concise quick-start, moving the full CLI reference into `docs/agent.md`.
   - Contributing + dual license note.
2. **`LICENSE` (MIT for code) + `LICENSE-CONTENT` (CC BY 4.0 for `wiki/` and guide).**
3. **`CREDITS.md`:** Primary sources (§19.5) and explicit attribution to Outcome School for post-mid-2026 summaries noted in Part 20.
4. **`CONTRIBUTING.md`**, `.github/ISSUE_TEMPLATE/` (*Content error* and *Topic request*), `.github/pull_request_template.md`, and `.github/CODEOWNERS` (`* @niket-sharma`).

### Definition of done

- All internal Markdown links in `README.md` and `docs/agent.md` resolve.
- `make lint && make test && make validate` pass.

---

## Phase 7 *(optional)* — Multi-provider LLM support + Streamlit Study Guide tab

1. Add `agent/llm.py` (`complete(messages, *, model, max_tokens, json_mode=False)`) with `LLM_MODEL` / `LLM_BASE_URL` env vars and `OPENAI_*` fallbacks.
2. Route `agent.py`, `interview.py`, `assess.py`, `maintain.py` through `llm.py`.
3. Add a **📖 Study Guide** tab in `agent/app.py` to browse guide parts and flip through active-recall flashcards inside Streamlit.

---

## Phase 8 *(optional)* — Launch

- Tag `v1.0.0` with release notes, configure GitHub Pages & repo About/topics, add `CHANGELOG.md` and social preview image.

---

## Final acceptance checklist

- [ ] CI green on `main` (lint, tests, validate, audit)
- [ ] Docs site live with MathJax, tags hub, dark mode, and mobile-friendly CSS; `mkdocs build --strict` passes
- [ ] README opens with goal-based study entry points and links to the site + single-file guide
- [ ] `wiki/guide/` has 19 parts + 14 practice pages + goal-oriented hub with `<details>` active-recall flashcards, regenerable with `make import-guide`
- [ ] ~595 practice questions + 80 rapid-fire questions in `wiki/qa/`, usable by `interview --no-llm`
- [ ] `make audit` reports 0 stub pages (after Phase 4); validator blocks placeholder text in `current` pages
- [ ] Guide ↔ concept two-way links + ASSESS weakness reports link back to guide sections
- [ ] `LICENSE`, `LICENSE-CONTENT`, `CREDITS.md`, `CONTRIBUTING.md`, `AGENTS.md` present
