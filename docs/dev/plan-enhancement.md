# AI Engineer Wiki — Enhancement Plan

> A consolidated plan for taking `ai-engineer-wiki` from its current state (37 pages, several critical bugs, interview-prep framing) to a clean, reusable, general AI engineering knowledge base (~85+ pages, working tooling, CI).
>
> Designed to be executed with Claude Code, one phase at a time. Each phase has a clear exit criterion and can be committed independently.

---

## How to use this plan

Open Claude Code in the repo root. For each phase below, paste the **prompt block** into Claude Code and review the diff before committing. Phases are ordered so that each one builds on the previous; do not skip ahead.

Every phase should end with a single commit using the message shown.

---

## Phase 0 — Repo Triage (Critical Bug Fixes)

**Goal:** Make `git clone && python cli.py` actually work.

### 0.1 Strip UTF-8 BOMs

Four Python files and `.gitignore` start with `\ufeff` (UTF-8 BOM). Python rejects this with `SyntaxError: invalid non-printable character U+FEFF`.

Affected files:
- `agent/agent.py`
- `agent/app.py`
- `agent/cli.py`
- `agent/wiki_tool.py`
- `.gitignore`

### 0.2 Fix the SyntaxError in `audit_wiki()`

In `agent/wiki_tool.py` around lines 301–313, the list literal uses the pattern `*x if cond else y` directly, which is not valid Python syntax. Rewrite using `report.extend(...)` calls. The whole `audit_wiki` operation is currently unreachable.

### 0.3 Fix numeric `relevance` in `_extract_frontmatter_info`

The audit tool only recognizes `relevance: high | medium | low`, but ~16 pages use numeric `relevance: 7/8/9/10`. Either:
- Make the parser accept both (map 8+ → high, 5–7 → medium, else low), OR
- Normalize all pages to the string form

Recommended: make the parser tolerant first (this phase), then normalize the data in Phase 1.

### 0.4 Remove duplicate, gitignored, broken `scripts/`

The repo has both `agent/fetch_sources.py` (working, canonical, referenced by README) and `scripts/fetch_sources.py` (broken — literal `\"` inside an f-string causes SyntaxError at line 457). `scripts/` is also in `.gitignore` but somehow tracked.

Delete `scripts/` entirely.

### Phase 0 prompt for Claude Code

```
Read SKILL.md, plan.md, and this enhancement-plan.md. Then execute Phase 0:

1. Strip the UTF-8 BOM (\ufeff) from agent/agent.py, agent/app.py, agent/cli.py,
   agent/wiki_tool.py, and .gitignore.
2. Fix the SyntaxError in audit_wiki() in agent/wiki_tool.py — rewrite the report
   construction using report.extend() instead of starred-conditional list literals.
3. Update _extract_frontmatter_info() to accept both string and numeric relevance
   values. Map 8+ → high, 5-7 → medium, anything else → low.
4. Delete the scripts/ directory entirely.
5. Verify by running: python3 -c "compile(open(f).read(), f, 'exec')" on every
   .py file in the repo. Report any failures.

Do not change any wiki content yet. Do not run the agent. Only make the bug
fixes above.
```

**Commit:** `fix: critical bugs (BOM, audit syntax, relevance parsing, dupe scripts)`

**Exit criteria:**
- [ ] All `.py` files compile cleanly
- [ ] `python agent/cli.py --help` (or equivalent import test) succeeds
- [ ] `scripts/` no longer exists
- [ ] `audit_wiki()` can be called without SyntaxError

---

## Phase 1 — Structural Cleanup

**Goal:** Remove duplicate directories, normalize frontmatter, restore corrupted docs, refresh stale index.

### 1.1 Delete duplicate `wiki/interview-qa/`

The repo has both `wiki/qa/` and `wiki/interview-qa/` with the same 7 files. They are byte-for-byte near-identical (only differ in title strings: `"Transformers Q&A"` vs `"Transformers  Q&A"` — the stripped "interview" left a dangling double space). `wiki/index.md` and `wiki_tool.py`'s precedence list both point at `qa/`.

Delete `wiki/interview-qa/` entirely. Keep `wiki/qa/`.

### 1.2 Restore corrupted `skill.md` and `plan.md`

A bad find-replace stripped every occurrence of the word "interview" from these two files, leaving artifacts like:
- `wiki/-qa/` (should be `wiki/qa/`)
- `" Q&A"` (double space — should be `" Interview Q&A"` or just `" Q&A"`)
- `"AI Engineer  Wiki"` (double space — should be `"AI Engineer Wiki"`)
- `" prep"`, `" Angles"`, `" reports"`, `" framing"`, etc.

For each occurrence, restore by either:
- Adding "Interview" back where it was stripped (if the context clearly implies interview prep), OR
- Removing the extra space (if the word is no longer needed in the general-knowledge-base framing)

Since we are repositioning this as a general AI engineering knowledge base (not interview prep), prefer the second option in most places — but check each occurrence in context.

### 1.3 Normalize all `relevance` frontmatter values

Convert every numeric `relevance: 7/8/9/10` to the string form (`high`/`medium`/`low`). This affects roughly 16 pages, mostly in `wiki/system-design/` and `wiki/companies/`.

Mapping:
- `9-10` → `high`
- `7-8` → `medium` *(unless content is genuinely deep — then high)*
- `1-6` → `low`

Use judgment on borderline cases. The audit tool's tolerance from Phase 0 means this is safe to do incrementally.

### 1.4 Regenerate `wiki/index.md` from the filesystem

The current index is significantly stale:
- Lists 4 companies; repo has 18
- Says `ml-platform` and `feature-store` are stubs; both are fully populated
- Claims "Pages: 34" but the repo has 37+

Write a script (or have Claude Code do it directly) that:
1. Walks `wiki/concepts/`, `wiki/system-design/`, `wiki/companies/`, `wiki/qa/`, `wiki/cheatsheets/`
2. Reads each page's frontmatter for the title and a one-line description
3. Groups by directory under the existing section headers
4. Outputs a fresh `wiki/index.md` with accurate counts in the header

Keep the Obsidian Dataview blocks at the bottom.

### 1.5 Create missing `raw/` subdirectories

`skill.md` specifies `raw/system-design/`, `raw/company-specific/`, and `raw/misc/`. None exist. Create them with `.gitkeep` files so the bootstrap matches the spec.

### Phase 1 prompt for Claude Code

```
Execute Phase 1 of enhancement-plan.md:

1. Delete wiki/interview-qa/ entirely. Confirm wiki/qa/ has all 7 expected files
   (agents-qa, behavioral-qa, mlops-qa, rag-qa, rl-qa, system-design-qa,
   transformers-qa) before deleting.

2. Restore skill.md and plan.md. Find every occurrence of double-space artifacts
   ("  ", " Q&A", " Wiki", " prep", " Angles", etc.) and "-qa/" path artifacts.
   Since this repo is being repositioned as a general knowledge base, prefer
   removing the extra space over restoring "interview". Show me a diff of every
   change before applying.

3. Normalize numeric relevance values in frontmatter to the string form
   (high/medium/low). Show me the list of affected files first.

4. Regenerate wiki/index.md from a filesystem scan. The new index should:
   - Have accurate page counts in the header
   - List ALL companies present (currently 18, not 4)
   - Group pages by their actual directory
   - Preserve the Obsidian Dataview blocks at the bottom
   - Use the existing section headers from the current index

5. Create raw/system-design/, raw/company-specific/, raw/misc/ with .gitkeep files.

Commit as: chore: structural cleanup (dedupe qa/, restore docs, normalize frontmatter, refresh index)
```

**Exit criteria:**
- [ ] `wiki/interview-qa/` deleted
- [ ] No double-space artifacts in `skill.md` or `plan.md`
- [ ] All frontmatter uses string `relevance` values
- [ ] `wiki/index.md` reflects actual repo state
- [ ] All `raw/` subdirs from the spec exist

---

## Phase 2 — Repositioning: General Knowledge Base

**Goal:** Remove interview-prep framing and company-specific content so the repo is genuinely a general AI engineering knowledge base.

### 2.1 Delete `wiki/companies/` entirely

The 18 company pages (Capital One, MassMutual, Fidelity, Exxon, Anthropic, OpenAI, Google DeepMind, Meta AI, NVIDIA, Apple, Tesla, Amazon AWS, Microsoft, Databricks, Snowflake, Scale AI, Hugging Face, Cohere) are either too generic to be useful or too specific to be interview prep. They don't belong in a general knowledge base.

If you want to keep them for personal use: move `wiki/companies/` to a separate private repo before deleting from this one.

### 2.2 Update `skill.md` to remove interview framing

Remove:
- "Interview Angles" required section from the page template (or rename to "Practical Applications" / "Common Questions")
- OP-5 COMPANY operation
- The "Company-Specific" row in the Topic Coverage Map
- The Capital One / MassMutual / Fidelity / Exxon example workflows in Section 10
- The "Generate company-specific study plans" reference

Replace OP-5 with something more useful for a general knowledge base, e.g. an OP-5 SUMMARIZE that creates digest pages summarizing multiple concepts.

### 2.3 Update `plan.md`

- Delete Phase 3 (Company-Specific Prep) entirely
- Renumber Phases 4–6 down by one
- Remove "before each interview" references in Phase 4
- Update the milestone checklist to remove company-specific milestones

### 2.4 Update `README.md`

- Remove any mention of interview prep
- Reframe the "About" description: "A living, compounding knowledge base for AI engineering — transformers, alignment, RAG, agents, MLOps, system design, and classic ML. Compiled from primary sources into interlinked concept pages. Knowledge compounds, never re-derive from scratch."
- Remove "Company prep" from the operations list

### 2.5 Update `wiki/index.md`

Remove the `## Companies` section entirely.

### 2.6 Update `agent/agent.py` system prompt

Remove the line `OP-5 COMPANY PREP: create/update company pages in wiki/companies/.` and update the OP list accordingly.

### Phase 2 prompt for Claude Code

```
Execute Phase 2 of enhancement-plan.md. This phase repositions the repo from
"interview prep" to "general AI engineering knowledge base."

1. Delete wiki/companies/ entirely (18 files). Confirm count before deleting.

2. Update skill.md:
   - Rename "Interview Angles" to "Practical Applications" in the page template
   - Remove OP-5 (COMPANY) entirely
   - Remove the "Company-Specific" row from the Topic Coverage Map
   - Remove company-related example workflows in Section 10
   - Remove any remaining interview-prep framing

3. Update plan.md:
   - Delete Phase 3 (Company-Specific Prep) entirely
   - Renumber subsequent phases
   - Update the milestone checklist

4. Update README.md to reframe as a general knowledge base. New description:
   "A living, compounding knowledge base for AI engineering — transformers,
   alignment, RAG, agents, MLOps, system design, and classic ML. Compiled
   from primary sources into interlinked concept pages."

5. Update wiki/index.md to remove the Companies section.

6. Update agent/agent.py system prompt to drop OP-5 COMPANY PREP from the
   operations list.

Show me a diff of every change to skill.md, plan.md, README.md, and agent.py
before applying.

Commit as: refactor: reposition as general AI engineering knowledge base
```

**Exit criteria:**
- [ ] `wiki/companies/` deleted
- [ ] No "interview" or company-specific framing in `skill.md`, `plan.md`, `README.md`
- [ ] Page template uses "Practical Applications" not "Interview Angles"
- [ ] Agent operations list no longer references companies

---

## Phase 3 — Reorganize Topic Coverage Map

**Goal:** Split the overstuffed `raw/mlops/` and add cleaner domains for the new content coming in Phases 5–8.

### 3.1 New domain structure

Old `raw/` structure had `mlops/` containing RAG, agents, MCP, LangGraph, reranking, vector DBs all mixed together. New structure:

| Domain | `raw/` folder | `wiki/` location |
|---|---|---|
| Transformer Architecture | `raw/transformers/` | `wiki/concepts/` |
| Fine-tuning & Alignment | `raw/rl-and-rlhf/` | `wiki/concepts/` |
| Inference & Serving | `raw/inference-serving/` *(new)* | `wiki/concepts/` |
| RAG & Retrieval | `raw/rag-retrieval/` *(renamed)* | `wiki/concepts/` |
| Agents & Orchestration | `raw/agents/` *(split from mlops)* | `wiki/concepts/` |
| Evaluation | `raw/evaluation/` *(new)* | `wiki/concepts/` |
| Production AI Systems | `raw/production-ai/` *(new — safety, cost, obs)* | `wiki/concepts/` |
| Classic ML & Statistics | `raw/statistics-and-ml/` | `wiki/concepts/` |
| System Design | `raw/system-design/` | `wiki/system-design/` |
| Coding & Algorithms | `raw/coding-and-algos/` | `wiki/concepts/` |

### 3.2 Migrate existing raw files

Move files from old `raw/mlops/` into the right new homes:
- `langgraph-overview.md` → `raw/agents/`
- `mcp-protocol-notes.md` → `raw/agents/`
- `react-agents-paper.md` → `raw/agents/`
- `rag-original-paper.md` → `raw/rag-retrieval/`
- `rag-systems-notes.md` → `raw/rag-retrieval/`
- `colbert-paper.md` → `raw/rag-retrieval/`
- `hyde-paper.md` → `raw/rag-retrieval/`
- `reranking-notes.md` → `raw/rag-retrieval/`
- `vector-db-comparison.md` → `raw/rag-retrieval/`

After move, `raw/mlops/` should be empty — remove it.

### 3.3 Update `skill.md` Topic Coverage Map

Replace the existing Section 6 Topic Coverage Map with the new structure above.

### Phase 3 prompt for Claude Code

```
Execute Phase 3 of enhancement-plan.md:

1. Create new raw/ subdirectories with .gitkeep:
   - raw/inference-serving/
   - raw/rag-retrieval/
   - raw/agents/
   - raw/evaluation/
   - raw/production-ai/

2. Move files out of raw/mlops/ into their new homes per the mapping in
   Section 3.2 of the enhancement plan. After moving, delete raw/mlops/.

3. For each moved file, also check if any wiki page has the old path in its
   "sources" frontmatter and update the reference.

4. Update skill.md Section 6 (Topic Coverage Map) with the new 10-domain
   structure.

Commit as: refactor: reorganize raw/ topic structure
```

**Exit criteria:**
- [ ] New `raw/` subdirs exist
- [ ] `raw/mlops/` no longer exists
- [ ] All files relocated correctly
- [ ] No broken `sources:` references in wiki frontmatter
- [ ] `skill.md` Topic Coverage Map updated

---

## Phase 4 — Tooling & Quality Infrastructure

**Goal:** Add basic dev ergonomics and CI so future contributions stay clean.

### 4.1 Add a top-level `Makefile`

```makefile
.PHONY: install chat ui audit fetch lint test clean

install:
	cd agent && pip install -r requirements.txt

chat:
	cd agent && python cli.py

ui:
	cd agent && streamlit run app.py

fetch:
	cd agent && python fetch_sources.py

audit:
	cd agent && python -c "from wiki_tool import audit_wiki; print(audit_wiki())"

lint:
	ruff check agent/
	python -m compileall -q agent/

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
```

### 4.2 Add a minimal `tests/` directory

Create `tests/test_wiki_tool.py` with at least:
- `test_audit_wiki_runs()` — imports and calls `audit_wiki()`, asserts it returns a string containing "Wiki Audit Report"
- `test_list_wiki_pages()` — asserts non-empty list
- `test_resolve_page_path()` — asserts a known page resolves
- `test_frontmatter_parses_numeric_relevance()` — regression test for the Phase 0 fix

### 4.3 Add `pyproject.toml`

Minimal one for ruff config + project metadata:

```toml
[project]
name = "ai-engineer-wiki"
version = "0.1.0"
description = "A living, compounding AI engineering knowledge base"
requires-python = ">=3.10"

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "W", "B"]
ignore = ["E501"]
```

### 4.4 Add `.github/workflows/ci.yml`

```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r agent/requirements.txt pytest ruff
      - run: make lint
      - run: make test
      - run: make audit
```

### 4.5 Add a pre-commit hook config (optional but recommended)

`.pre-commit-config.yaml`:
```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.5.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: fix-byte-order-marker   # prevents the BOM bug from recurring
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.4.0
    hooks:
      - id: ruff
```

### Phase 4 prompt for Claude Code

```
Execute Phase 4 of enhancement-plan.md:

1. Create a top-level Makefile with install/chat/ui/audit/fetch/lint/test/clean
   targets per Section 4.1.

2. Create tests/ directory with test_wiki_tool.py containing at minimum:
   - test_audit_wiki_runs
   - test_list_wiki_pages
   - test_resolve_page_path
   - test_frontmatter_parses_numeric_relevance

3. Create pyproject.toml per Section 4.3.

4. Create .github/workflows/ci.yml per Section 4.4.

5. Create .pre-commit-config.yaml per Section 4.5.

6. Add pytest and ruff to agent/requirements.txt under a "dev" section
   (or create requirements-dev.txt).

7. Run `make lint` and `make test` locally. Report results.

Commit as: feat: add Makefile, tests, ruff, CI, pre-commit
```

**Exit criteria:**
- [ ] `make install && make test` passes
- [ ] `make audit` produces a valid report
- [ ] CI workflow file exists and is syntactically valid
- [ ] Pre-commit config exists

---

## Phase 5 — Backfill Real Ingests from Existing `raw/`

**Goal:** Replace `sources: ["training-knowledge"]` with actual file paths by running real INGEST passes on the raw files that already exist.

This is the highest-leverage cleanup remaining — it turns the wiki from "looks like it was compiled from sources" into "actually was."

### 5.1 What's there to ingest

`raw/` already contains hand-written summaries (per the Phase 3 reorg):
- `raw/transformers/`: attention-is-all-you-need, flash-attention, flash-attention-2, gqa, karpathy-gpt-lecture-notes, rope
- `raw/rl-and-rlhf/`: dpo-paper, grpo-deepseek-notes, lora-paper, ppo-notes, qlora-paper, rlhf-overview
- `raw/rag-retrieval/`: colbert, hyde, rag-original, rag-systems, reranking, vector-db-comparison
- `raw/agents/`: langgraph-overview, mcp-protocol-notes, react-agents-paper
- `raw/statistics-and-ml/`: bayesian-inference, bias-variance-regularization, causal-inference, ensemble-methods, evaluation-metrics, probability-and-statistics
- `raw/coding-and-algos/`: leetcode-patterns, python-ml-libraries

Roughly 25 raw files to ingest.

### 5.2 Ingest process

For each raw file, run OP-1 INGEST per `skill.md`. For each affected wiki page:
- Read the existing wiki page
- Compare to the raw source
- Update factual content where the source is more authoritative
- Replace `sources: ["training-knowledge"]` with the actual raw path
- Update `last_updated`
- Append a log entry to `wiki/log.md`

### 5.3 Don't re-derive — augment

Most wiki pages have good content already. The goal is *attribution and refinement*, not rewriting. If the raw source adds nothing the page doesn't already have, just update the frontmatter and move on.

### Phase 5 prompt for Claude Code

```
Execute Phase 5 of enhancement-plan.md. Run real INGEST passes for the ~25
raw files currently in the repo.

For each raw file in raw/transformers/, raw/rl-and-rlhf/, raw/rag-retrieval/,
raw/agents/, raw/statistics-and-ml/, and raw/coding-and-algos/:

1. Read the raw source.
2. Identify which wiki page(s) it maps to.
3. Compare raw content to existing wiki content. If the raw source has
   additional facts, formulas, or clarifications, integrate them.
4. Update the wiki page's frontmatter:
   - Replace "training-knowledge" with the actual raw/ path in sources
   - Update last_updated to today
5. Append an INGEST entry to wiki/log.md per the OP-1 format in skill.md.

Work in batches: one raw/ subdir at a time. After each batch, show me a
summary of changes (pages updated, new facts added, anything that needed
flagging).

Do not invent content not in the raw source. If a wiki page is already
deeper than the raw source, just update frontmatter — don't dilute the page.

Start with raw/transformers/ as the first batch.

Commit per batch as: feat(ingest): <batch-name> sources → wiki
```

**Exit criteria:**
- [ ] No wiki page has `sources: ["training-knowledge"]` (except where genuinely no raw source exists yet)
- [ ] `wiki/log.md` has an INGEST entry for every raw file processed
- [ ] No contradictions silently overwritten — all flagged with ⚠️
- [ ] Git history shows one commit per batch

---

## Phase 6 — New Content: Tier 1 (Evaluation)

**Goal:** Address the single biggest content gap. Every AI engineering interview asks "how would you measure this," and the wiki currently has nothing dedicated.

### 6.1 New pages to create

| Page | Domain | Key content |
|---|---|---|
| `llm-evaluation.md` | Evaluation | Task benchmarks (MMLU, GSM8K, HumanEval, MT-Bench), LLM-as-judge, pairwise eval, win rates, contamination |
| `rag-evaluation.md` | Evaluation | RAGAS metrics (faithfulness, answer relevance, context precision/recall), needle-in-haystack, retrieval-aware eval |
| `agent-evaluation.md` | Evaluation | Task success, trajectory eval, AgentBench, SWE-bench, τ-bench |
| `embedding-evaluation.md` | Evaluation | MTEB, retrieval recall@k, NDCG, MRR, what each captures |
| `offline-vs-online-eval.md` | Evaluation | Counterfactuals, A/B test power, novelty effects, interleaving |

### 6.2 Approach

Create as stubs first (full frontmatter, section headers, TL;DR only). Then either:
- Drop relevant sources into `raw/evaluation/` and ingest, OR
- Ask Claude Code to populate from its training knowledge with citations to public sources (HELM paper, RAGAS paper, LangChain eval docs)

Add each page to `wiki/index.md` under a new `## Evaluation` section.

### Phase 6 prompt for Claude Code

```
Execute Phase 6 of enhancement-plan.md. Create the Evaluation domain.

1. Create 5 new wiki pages in wiki/concepts/ per Section 6.1, using the
   page template from skill.md Section 5. Set status: stub, relevance: high.
   Cross-link them to existing pages (rag-systems, langgraph-agents,
   vector-databases, etc.) using [[wiki-links]].

2. Add a new "## Evaluation" section to wiki/index.md listing all 5 pages.

3. Update skill.md Section 6 (Topic Coverage Map) — the Evaluation row
   should already exist from Phase 3; verify it does.

4. For each new page, populate Section 1 (TL;DR), Section 2 (Intuition),
   and Section 7 (Connections) — leave Technical Detail, Variants,
   Tradeoffs, and Practical Applications as headers only with a
   "<!-- to be filled -->" placeholder.

5. Append a log entry to wiki/log.md noting the 5 new stub pages.

After review, ask me whether to proceed with full population from training
knowledge or wait for me to drop raw sources into raw/evaluation/.

Commit as: feat(concepts): add evaluation domain stubs (5 pages)
```

**Exit criteria:**
- [ ] 5 new pages exist in `wiki/concepts/`
- [ ] All have full frontmatter, TL;DR, Intuition, Connections populated
- [ ] `wiki/index.md` has new Evaluation section
- [ ] Cross-links to existing pages are valid (no broken `[[wiki-links]]`)

---

## Phase 7 — New Content: Tier 2 (Inference & Serving)

**Goal:** Pull inline mentions out of `llm-serving-infra.md` into dedicated, linkable pages.

### 7.1 New pages

| Page | Key content |
|---|---|
| `quantization.md` | INT8/INT4, GPTQ, AWQ, bitsandbytes, FP8 vs BF16, accuracy/throughput tradeoffs |
| `speculative-decoding.md` | Draft model + verifier, Medusa, EAGLE, lookahead decoding |
| `paged-attention.md` | Block-based KV cache, vLLM mechanics, fragmentation |
| `continuous-batching.md` | In-flight batching vs static, vLLM/TGI implementations |
| `tensor-parallelism.md` | Megatron-style splits, when to use TP vs PP vs SP |

### Phase 7 prompt for Claude Code

```
Execute Phase 7 of enhancement-plan.md. Create the Inference & Serving
expansion.

1. Create 5 new wiki pages in wiki/concepts/ per Section 7.1.

2. For each, extract relevant content already present in
   wiki/system-design/llm-serving-infra.md and lift it into the dedicated
   page. Don't duplicate — replace the inline section in llm-serving-infra.md
   with a brief paragraph and a link to the new page.

3. Update llm-serving-infra.md to link out to the new dedicated pages.

4. Add an "## Inference & Serving" subsection to wiki/index.md (or expand
   the existing transformer section to include these).

5. Log all changes.

Commit as: feat(concepts): split inference & serving into dedicated pages
```

**Exit criteria:**
- [ ] 5 new pages exist
- [ ] `llm-serving-infra.md` is shorter and links to the new pages
- [ ] No duplicated content

---

## Phase 8 — New Content: Tier 3 (Production AI Systems)

**Goal:** Cover the "have you actually shipped this" topics.

### 8.1 New pages

| Page | Key content |
|---|---|
| `prompt-injection.md` | Direct vs indirect, data exfil, mitigation patterns |
| `safety-and-guardrails.md` | Input/output filtering, NeMo Guardrails, Llama Guard, jailbreak taxonomy |
| `cost-optimization.md` | Prompt caching, semantic caching, model routing, distillation, batch APIs |
| `observability-llm.md` | Token/latency/cost tracking, Langfuse/LangSmith/Arize, trace structure |
| `model-routing.md` | Multi-model gateways, cost/quality routing, fallbacks |

### Phase 8 prompt for Claude Code

```
Execute Phase 8 of enhancement-plan.md. Create the Production AI Systems
domain.

1. Create 5 new wiki pages in wiki/concepts/ per Section 8.1 using the
   standard template.

2. Add a new "## Production AI Systems" section to wiki/index.md.

3. Cross-link to existing pages: langgraph-agents (for guardrails),
   mcp-protocol (for tool safety), llm-serving-infra (for observability),
   etc.

4. Log all changes.

Commit as: feat(concepts): add production AI systems domain (5 pages)
```

**Exit criteria:**
- [ ] 5 new pages exist with full frontmatter
- [ ] New section in index
- [ ] Cross-links resolve

---

## Phase 9 — New Content: Tier 4 (Classic ML Foundations)

**Goal:** Round out the statistics-and-ml domain. The wiki overweights LLMs; senior DS roles still test these heavily.

### 9.1 New pages

| Page | Domain |
|---|---|
| `gradient-boosting.md` | XGBoost vs LightGBM vs CatBoost, regularization, feature importance |
| `calibration.md` | Platt scaling, isotonic regression, ECE, reliability diagrams |
| `imbalanced-classification.md` | SMOTE, class weights, threshold tuning, focal loss |
| `feature-engineering.md` | Target encoding, leakage, interactions, monotonicity |
| `model-monitoring.md` | PSI, KL divergence, KS test, concept vs covariate drift |
| `ab-testing.md` | Power, MDE, CUPED, sequential testing, SRM |

### Phase 9 prompt for Claude Code

```
Execute Phase 9 of enhancement-plan.md. Create the Classic ML Foundations
expansion.

1. Create 6 new wiki pages in wiki/concepts/ per Section 9.1.

2. These should feel substantive — not just LLM-adjacent. Cover the math,
   the typical industry use cases, and the gotchas that experienced
   practitioners get asked about.

3. Cross-link to the existing raw/statistics-and-ml/ files in the sources
   frontmatter where appropriate.

4. Add a "## Classic ML & Statistics" section to wiki/index.md if it
   doesn't already exist.

5. Log all changes.

Commit as: feat(concepts): add classic ML foundations (6 pages)
```

**Exit criteria:**
- [ ] 6 new pages exist
- [ ] Content is substantive (not just stub) for each
- [ ] Index updated

---

## Phase 10 — New Content: Tier 5 (Retrieval Depth)

**Goal:** Deepen the RAG domain beyond `rag-systems`, `vector-databases`, `reranking`.

### 10.1 New pages

| Page | Key content |
|---|---|
| `embedding-models.md` | BERT vs SBERT vs E5 vs BGE vs Voyage, contrastive training, hard negatives |
| `chunking-strategies.md` | Fixed/recursive/semantic/late chunking, size vs quality tradeoffs |
| `hybrid-search.md` | BM25 + dense, RRF (reciprocal rank fusion), weighting |
| `query-rewriting.md` | HyDE, decomposition, step-back prompting, multi-query |
| `bm25-and-sparse-retrieval.md` | TF-IDF math, BM25 derivation, when sparse still wins |

### Phase 10 prompt for Claude Code

```
Execute Phase 10 of enhancement-plan.md. Deepen the RAG & Retrieval domain.

1. Create 5 new wiki pages in wiki/concepts/ per Section 10.1.

2. Update existing rag-systems.md to link out to these new pages instead
   of duplicating content.

3. Update reranking.md to cross-link with hybrid-search.md (they're
   complementary).

4. Add the new pages to the RAG section of wiki/index.md.

5. If any raw/rag-retrieval/ files are good ingest candidates, run OP-1
   INGEST on them as part of populating the new pages.

6. Log all changes.

Commit as: feat(concepts): deepen RAG & retrieval domain (5 pages)
```

**Exit criteria:**
- [ ] 5 new pages exist
- [ ] `rag-systems.md` is leaner and links out
- [ ] Index updated

---

## Phase 11 — New Content: Tiers 6–11 (Remaining Domains)

**Goal:** Fill out the rest of the priority list. Each tier is a self-contained mini-phase.

### 11.1 Prompting & Structured Generation (Tier 6)

- `chain-of-thought.md` — CoT, self-consistency, ToT
- `prompt-engineering.md` — Few-shot, instruction, role, format, output schemas
- `function-calling.md` — JSON mode, tool schemas, parallel calls; contrast with MCP
- `structured-output.md` — Pydantic + Instructor, Outlines/Guidance, constrained decoding

### 11.2 Training Mechanics (Tier 7)

- `mixed-precision-training.md` — FP16 vs BF16 vs FP8, loss scaling
- `gradient-checkpointing.md` — Memory vs recompute tradeoff
- `distributed-training.md` — DDP vs FSDP vs ZeRO 1/2/3
- `optimizers.md` — Adam, AdamW, Lion, Shampoo; AdamW memory math
- `learning-rate-schedules.md` — Warmup, cosine, WSD

### 11.3 Agent Depth (Tier 8)

- `agent-architectures.md` — ReAct, Reflexion, Plan-and-Execute
- `tool-use.md` — Schemas, error handling, selection
- `agent-memory.md` — Short-term, long-term, episodic, semantic
- `multi-agent-systems.md` — AutoGen, CrewAI, supervisor patterns
- `agentic-rag.md` — Query routing, adaptive retrieval, corrective RAG, self-RAG

### 11.4 System Design Expansion (Tier 9)

- `recommendation-system-design.md` — Two-tower, candidate gen + ranking
- `search-system-design.md` — Query understanding → retrieval → ranking
- `embedding-service-design.md` — Batch + streaming, versioning
- `ml-feature-pipeline-design.md` — Streaming + batch feature computation

### 11.5 Classic ML cont. (Tier 10)

- `time-series.md` — ARIMA, Prophet, state-space, when DL loses
- `causal-inference.md` — DiD, IV, propensity scores, uplift
- `interpretability.md` — SHAP, LIME, PDP, ICE
- `bayesian-methods.md` — MCMC, variational inference

### 11.6 Coding Patterns (Tier 11)

- `dynamic-programming.md`
- `graph-algorithms.md`
- `two-pointers-sliding-window.md`
- `heap-patterns.md`
- `pytorch-internals.md` — Autograd, custom layers

### Phase 11 prompt for Claude Code (per sub-tier)

```
Execute Phase 11.<N> of enhancement-plan.md. Create the <domain> pages.

1. Create the N pages listed in Section 11.<N> using the standard template.

2. Set initial status to "stub" with relevance: high or medium per the
   topic's centrality. Populate TL;DR + Intuition + Connections.
   Leave deeper sections as headers with "<!-- to be filled -->" markers.

3. Add to wiki/index.md under the appropriate section.

4. Log the batch.

After this batch, run audit_wiki() and report orphans, stubs, and
missing-page references.

Commit as: feat(concepts): add <domain> stubs (N pages)
```

**Exit criteria for full Phase 11:**
- [ ] ~25 new pages exist across 6 sub-tiers
- [ ] Each has full frontmatter and Connections section
- [ ] Index updated under appropriate sections
- [ ] Audit shows no new broken links

---

## Phase 12 — Publishing (Optional)

**Goal:** Make the wiki publicly browsable, suitable for portfolio.

### 12.1 MkDocs setup

```bash
pip install mkdocs-material
```

Create `mkdocs.yml`:

```yaml
site_name: AI Engineer Wiki
site_description: A living, compounding knowledge base for AI engineering
docs_dir: wiki
theme:
  name: material
  features:
    - navigation.tabs
    - navigation.sections
    - search.suggest
    - search.highlight
plugins:
  - search
  - tags
markdown_extensions:
  - admonition
  - pymdownx.details
  - pymdownx.superfences
  - footnotes
  - toc:
      permalink: true
```

### 12.2 Convert Obsidian `[[wiki-links]]` to standard Markdown links

Either write a pre-build script, or use the `mkdocs-roamlinks-plugin`. The script approach is more portable.

### 12.3 GitHub Pages deployment

Add a `.github/workflows/docs.yml`:

```yaml
name: Deploy docs
on:
  push:
    branches: [main]
jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install mkdocs-material
      - run: mkdocs gh-deploy --force
```

### Phase 12 prompt for Claude Code

```
Execute Phase 12 of enhancement-plan.md. Set up MkDocs publishing.

1. Create mkdocs.yml per Section 12.1.

2. Write a small script scripts/wikilinks_to_md.py (use this name even
   though we deleted scripts/ earlier — that was for the broken duplicate)
   that converts [[page-name]] to [page-name](page-name.md) at build time.
   Hook it into the MkDocs build via a pre-build hook.

3. Create .github/workflows/docs.yml per Section 12.3.

4. Test locally with `mkdocs serve` and report what works/doesn't.

5. Update README.md to link to the published site.

Commit as: feat: publish via MkDocs + GitHub Pages
```

**Exit criteria:**
- [ ] `mkdocs serve` renders the site locally
- [ ] Wiki-links resolve correctly
- [ ] CI deploys on push to main

---

## Final state

After all phases:

| Metric | Before | After |
|---|---|---|
| Concept pages | 15 | ~60 |
| System design pages | 4 | 8 |
| Q&A files | 7 (× 2 duplicate dirs) | 7 |
| Cheatsheets | 3 | 3+ |
| Company pages | 18 | 0 |
| Total wiki pages | 37 | ~85 |
| Critical bugs | 4 | 0 |
| Tests | 0 | ≥4 |
| CI | None | Lint + test + audit |
| Public docs site | No | Yes (optional) |
| Frontmatter consistent | No | Yes |
| Real ingest history | No | Yes (~25 sources) |

---

## Order-of-operations summary

Run phases in this order. Each is independently committable.

1. **Phase 0** — Critical bug fixes (BOMs, audit syntax, scripts/) — ~30 min
2. **Phase 1** — Structural cleanup (dedupe, normalize, index refresh) — ~1 hour
3. **Phase 2** — Reposition as general knowledge base (delete companies) — ~30 min
4. **Phase 3** — Reorganize raw/ topic structure — ~30 min
5. **Phase 4** — Tooling (Makefile, tests, CI, pre-commit) — ~1 hour
6. **Phase 5** — Backfill real ingests — ~2 hours
7. **Phase 6** — Evaluation domain — ~1 hour
8. **Phase 7** — Inference & Serving expansion — ~1 hour
9. **Phase 8** — Production AI Systems — ~1 hour
10. **Phase 9** — Classic ML foundations — ~1.5 hours
11. **Phase 10** — Retrieval depth — ~1 hour
12. **Phase 11** — Remaining domains (split into 6 sessions) — ~3 hours
13. **Phase 12** — Publishing (optional) — ~1 hour

Total: ~15 hours of supervised Claude Code work, spread across as many sessions as you want.

---

*Enhancement plan v1.0 — generated for niket-sharma/ai-engineer-wiki.*
*Use with Claude Code. Start at Phase 0 and work forward. Each phase is self-contained.*