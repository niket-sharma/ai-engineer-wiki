"""Tests for scripts/import_question_bank.py and compatibility with agent.interview."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = REPO_ROOT / "agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import interview  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "import_question_bank", REPO_ROOT / "scripts" / "import_question_bank.py"
)
iqb = importlib.util.module_from_spec(spec)
sys.modules["import_question_bank"] = iqb
spec.loader.exec_module(iqb)

FIXTURE = """---
title: "Fixture"
---

# Part 18 — Rapid-Fire Q&A Bank

## Fundamentals

1. **Why scale attention?** Prevents softmax saturation.

# Part 20 — Practice Question Bank

## 20.4 Serving Hardware and Scale

**1. What is the KV cache?**
Stores past K and V tensors during decoding (→ 7.3).

**2. How does continuous batching improve GPU utilization?**
Inserts new requests per iteration instead of waiting for the full batch.

**3. Scenario: Your p99 latency doubled after launch. How do you debug?**
Check long prompts hogging prefill, KV preemption, and queueing.

## 20.13 Hands-On Coding

**1. Code a minimal RAG retriever.**
```python
def retrieve(q, vecs):
    return vecs @ q
```
"""


def test_levels_code_fences_dedupe_and_interview_parser(tmp_path):
    src = tmp_path / "guide.md"
    src.write_text(FIXTURE, encoding="utf-8")
    qa_dir = tmp_path / "qa"
    qa_dir.mkdir()

    # Pre-existing human-written QA file with a near-duplicate question
    (qa_dir / "human-qa.md").write_text(
        "## L1\n\n### Q1. What is the KV cache?\n\n**A:** Existing answer.\n",
        encoding="utf-8",
    )

    summary = iqb.import_question_bank(src, qa_dir, last_updated="2026-12-13")

    # 1 duplicate skipped ("What is the KV cache?")
    assert len(summary["skipped"]) == 1
    assert summary["per_file"]["inference-serving-qa.md"] == {
        "L1": 0, "L2": 1, "L3": 1, "total": 2,
    }
    assert summary["per_file"]["coding-qa.md"] == {
        "L1": 0, "L2": 1, "L3": 0, "total": 1,
    }
    assert summary["per_file"]["rapid-fire-qa.md"] == {
        "L1": 1, "L2": 0, "L3": 0, "total": 1,
    }

    coding_text = (qa_dir / "coding-qa.md").read_text(encoding="utf-8")
    assert "```python\ndef retrieve(q, vecs):" in coding_text

    # Verify the REAL agent/interview.py::parse_qa_bank parses our generated files
    inf_text = (qa_dir / "inference-serving-qa.md").read_text(encoding="utf-8")
    scope = interview.Scope(
        topic="kv-cache",
        concepts=["kv-cache", "continuous-batching"],
        concept_pages={},
        qa_pages={
            "wiki/qa/inference-serving-qa.md": inf_text,
            "wiki/qa/coding-qa.md": coding_text,
        },
    )
    parsed = interview.parse_qa_bank(scope)
    assert len(parsed) == 3
    levels = sorted(q.level for q in parsed)
    # L2 -> 3, L3 -> 4 per interview.QA_LEVEL_MAP
    assert levels == [3, 3, 4]

    # Idempotence
    before = {p.name: p.read_text(encoding="utf-8") for p in qa_dir.glob("*.md")}
    iqb.import_question_bank(src, qa_dir, last_updated="2026-12-13")
    after = {p.name: p.read_text(encoding="utf-8") for p in qa_dir.glob("*.md")}
    assert before == after
