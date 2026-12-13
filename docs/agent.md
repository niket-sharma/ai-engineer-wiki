# Mock-Interview & Wiki Agent Reference

Full CLI, Streamlit UI, Elo difficulty, and self-maintenance documentation for `agent/`.

## Setup

```bash
cd agent
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional environment variables (shell or `.env` at repo root):

```bash
export OPENAI_API_KEY="your_key_here"
export OPENAI_MODEL="gpt-4o"      # default
export AGENT_MAX_TOKENS="4096"    # default
```

## Operations

| Op | Trigger | What happens |
|---|---|---|
| **INGEST** | `Ingest raw/...` | Read raw source, update/create wiki pages, update index, append log |
| **QUERY** | `What does the wiki say about...` | Answer from compiled wiki only via `wiki_lookup`, cite `[[page-slug]]` |
| **AUDIT** | `make audit` / `audit the wiki` | Contradictions, orphans, stubs, missing pages, stale pages |
| **GENERATE** | `Generate questions on...` | L1/L2/L3 Q&A pages in `wiki/qa/` |
| **CHEATSHEET** | `Make a cheatsheet for...` | Quick-reference pages in `wiki/cheatsheets/` |
| **INTERVIEW** | `python cli.py interview` or "interview me on X" | Adaptive Elo-banded mock interview; transcript to `raw/interviews/` |
| **ASSESS** | `python cli.py assess` or "assess my interview" | Grade vs wiki rubrics, Elo updates, report + guide revision links in `wiki/reports/` |
| **MAINTAIN** | `python cli.py maintain` or weekly GitHub Action | Consume queue, fetch watchlist, draft pages, open a PR (never pushes main) |

## Adaptive Difficulty (Elo)

Each concept carries an Elo rating (start `1200`). Question levels `1–5` map to opponent ratings `1000–1800`; questions are picked within `±150` of your rating (the productive-struggle zone). Scores `0–1 / 2 / 3–4` map to `loss / draw / win`; `K=32` for a concept's first 5 sessions, then `16`. Only `ASSESS` writes `state/skill_ratings.json`.

## CLI Reference

### 1. Terminal Chat REPL

```bash
make chat
# or: cd agent && python cli.py
```

### 2. Interview Subcommand

```bash
python cli.py interview --topic kv-cache --style drill --questions 5
python cli.py interview --topic transformers --style deep
python cli.py interview --weakest                     # picks your 3 lowest-rated concepts
python cli.py interview --topic rag --no-llm          # offline: wiki/qa/ bank only, no API calls
```

| Flag | Default | Description |
|---|---|---|
| `--topic <slug>` | — | Wiki concept slug to interview on (e.g., `kv-cache`, `rag`, `transformers`) |
| `--style` | `drill` | Session style: `drill`, `deep`, `system-design`, `behavioral` |
| `--questions N` | `5` | Max questions per session |
| `--duration N` | none | Time-cap in minutes |
| `--level N` | auto | Override starting difficulty `1–5` (bypasses Elo) |
| `--weakest` | false | Interview on your 3 lowest-rated concepts |
| `--tutor` | false | Allow corrective nudges mid-session |
| `--company <slug>` | none | Bias questions toward a company's interview style |
| `--no-llm` | false | Question-bank only; skips all API calls |

### 3. Assess Subcommand

```bash
python cli.py assess
python cli.py assess --transcript raw/interviews/2026-06-11-kv-cache-drill.md
```

Writes a scored report (with recommended `[[guide-XX#sec-Y-Z]]` revision links for weak concepts) to `wiki/reports/`, updates `state/skill_ratings.json`, and queues follow-up tasks in `state/maintenance_queue.json`.

### 4. Maintain Subcommand

```bash
python cli.py maintain --dry-run --no-fetch   # queue only, no network, no PR
python cli.py maintain --dry-run              # fetch watchlist, no PR
python cli.py maintain --no-llm               # offline bookkeeping only
python cli.py maintain                        # full run (needs `gh` CLI)
```

Safety rails: never deletes pages, never touches `state/skill_ratings.json`, hard cap of `12` pages per run, gated by `scripts/validate_wiki.py`.

### 5. Streamlit Web UI

```bash
make ui
# opens http://localhost:8501 (Chat / Interview / History tabs)
```

## Makefile Shortcuts

```bash
make lint           # ruff check + compileall on agent/
make test           # offline pytest suite
make validate       # wiki integrity gate
make audit          # wiki health report
make update-index   # refresh page/stub counts in wiki/index.md
make import-guide   # regenerate wiki/guide/ from raw/guide/ (+ crosslinks)
make import-qa      # regenerate wiki/qa/ banks from raw/guide/
make crosslink      # refresh guide <-> concept two-way links
```
