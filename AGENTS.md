# AGENTS.md

Tool-neutral guidance for any coding agent or contributor working in `ai-engineer-wiki`.
(For Claude Code, you can run `ln -sf AGENTS.md CLAUDE.md` locally.)

## Ground Rules & Invariants

- **Never edit `raw/`.** It is immutable source material. Adding new files under `raw/` is fine; modifying existing ones is not (only `ASSESS` may flip `assessed: true` on transcripts in `raw/interviews/`).
- **Never edit `state/skill_ratings.json`.** Only `ASSESS` writes Elo ratings.
- **Never push directly to `main`.** Work on feature branches and PRs.
- **Keep `skill.md` at the repo root.** `agent/agent.py` loads `REPO_ROOT / "skill.md"` at import time into `SYSTEM_PROMPT`, and `tests/test_state_seeds.py` tests it.
- **Tests stay offline.** Fake every LLM and network call. No API keys in code, tests, or CI logs.
- **Wiki page frontmatter schema** (enforced by `scripts/validate_wiki.py` on `concepts/`, `system-design/`, `companies/`, and `guide/`):
  - Required fields: `title`, `tags`, `related`, `sources`, `relevance`, `last_updated`, `status` (plus `aliases` recommended).
  - `status`: `current | outdated | stub`. Pages with `status: current` must not contain placeholder text (`<!-- to be filled -->`, `| ... | ... |`, or stub template bullets).
  - `relevance`: `high | medium | low` (or numeric 1–10).
  - `last_updated`: `YYYY-MM-DD`.
- **Wiki links:** Use `[[slug]]`, `[[slug|label]]`, or `[[slug#anchor]]`. Every non-index slug (filename without `.md`) must be unique across `wiki/`.
- **Concept-page house style** (section order): `TL;DR · Intuition · Technical Detail · Variants & Extensions · Tradeoffs · Practical Applications · Connections · Sources`.
- **Contradictions:** Flag with `> ⚠️ CONTRADICTION:` blockquotes — never silently overwrite.
- **Log writes:** Append an entry to `wiki/log.md` (`## [OP] YYYY-MM-DD HH:MM`) after any non-trivial wiki update.
- **Before declaring done:** Run `make lint && make test && make validate && make audit`.

## Repository Map

- `raw/` — Immutable source material (`raw/guide/`, `raw/interviews/`, `raw/auto/`, topic folders).
- `wiki/` — Compiled Markdown knowledge base (the agent writes only here):
  - `wiki/guide/` — Imported AI / LLM Engineering Interview Revision Guide (Parts 1–19 + `practice/`).
  - `wiki/concepts/` — Deep-dive concept pages.
  - `wiki/system-design/` — System design walkthroughs.
  - `wiki/qa/` — L1/L2/L3 Q&A banks used by the interview agent (`--no-llm` and adaptive sessions).
  - `wiki/cheatsheets/` — Quick-reference sheets.
  - `wiki/reports/` — Interview weakness reports (written by `ASSESS`, excluded from public site).
  - `wiki/index.md`, `wiki/log.md` — Global TOC and append-only operation log.
- `state/` — Git-versioned interview state (`skill_ratings.json`, `maintenance_queue.json`, `assessment_log.jsonl`, `maintain_state.json`).
- `agent/` — Python agent (`agent.py`, `wiki_tool.py`, `interview.py`, `assess.py`, `maintain.py`, `cli.py`, `app.py`, `fetch_sources.py`, `prompts/`, `watchlist.yaml`).
- `scripts/` — Repo automation (`validate_wiki.py`, `wikilinks_to_md.py`, `update_index_stats.py`, `import_guide.py`, `import_question_bank.py`, `crosslink.py`).
- `tests/` — Offline pytest suite (all LLM calls faked).
- `docs/dev/` — Design specs and historical planning documents (`interview-agent-spec.md`, `plan.md`, `plan-enhancement.md`).
- `skill.md` — Operating spec injected into `agent/agent.py`'s system prompt.

## Wiki Operations (defined in `skill.md`)

| Op | Trigger | What happens |
|---|---|---|
| **INGEST** | `Ingest raw/...` | Read raw source, update/create wiki pages, update index, append log |
| **QUERY** | `What does the wiki say about...` | Answer from compiled wiki only via `wiki_lookup`, cite `[[slug]]` |
| **AUDIT** | `make audit` / `Audit the wiki` | Report contradictions, orphans, stubs, missing pages, stale pages |
| **GENERATE** | `Generate questions on...` | Create L1/L2/L3 Q&A in `wiki/qa/` |
| **CHEATSHEET** | `Make a cheatsheet for...` | Create/update `wiki/cheatsheets/<topic>.md` |
| **INTERVIEW** | `cd agent && python cli.py interview --topic <slug>` | Adaptive Elo-banded mock interview → transcript in `raw/interviews/` |
| **ASSESS** | `cd agent && python cli.py assess` | Grade transcript against wiki pages, update Elo, write report in `wiki/reports/` |
| **MAINTAIN** | `cd agent && python cli.py maintain` | Consume queue, fetch watchlist, draft pages, open PR (≤12 pages/run, never deletes) |

## Common Commands

```bash
make lint           # ruff check + compileall on agent/
make test           # offline pytest suite
make validate       # wiki integrity gate (scripts/validate_wiki.py)
make audit          # wiki health report
make update-index   # recompute Pages/Stubs counts in wiki/index.md
make import-guide   # regenerate wiki/guide/ from raw/guide/ (+ crosslinks)
make import-qa      # regenerate imported Q&A banks in wiki/qa/
make crosslink      # refresh two-way guide <-> concept links
```
