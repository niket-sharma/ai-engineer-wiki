"""Tests for scripts/import_guide.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

spec_ig = importlib.util.spec_from_file_location(
    "import_guide", REPO_ROOT / "scripts" / "import_guide.py"
)
import_guide_mod = importlib.util.module_from_spec(spec_ig)
sys.modules["import_guide"] = import_guide_mod
spec_ig.loader.exec_module(import_guide_mod)

spec_vw = importlib.util.spec_from_file_location(
    "validate_wiki", REPO_ROOT / "scripts" / "validate_wiki.py"
)
validate_wiki = importlib.util.module_from_spec(spec_vw)
spec_vw.loader.exec_module(validate_wiki)

FIXTURE_GUIDE = """---
title: "Fixture Guide"
date: "November 2026"
---

# How to use this guide

Intro text.

# Part 2 — Transformers in Depth

## 2.1 Attention

Core idea (→ 7.3) and (→ 7.1, 16.6) and (→ Part 2, 5).

```python
# Part 99 — Comment inside code block must NOT split
ids = torch.tensor([[next_id]])
```

# Part 16 — Coding Drills

## 16.1 Softmax

```python
def softmax(x):
    return x
```

# Part 18 — Rapid-Fire Q&A Bank

## Fundamentals

1. **Why scale attention?** To prevent softmax saturation.

# Part 20 — Practice Question Bank

Intro paragraph for practice.

## 20.1 Core LLM Concepts

**1. What is attention?**
Weighted average of values (→ 2.1–2.3) and (→ 20.12 Q36).

## 20.12 Design Rounds

**36. Design a gateway.**
Use auth, routing, and rate limits (→ Part 7).
"""


def test_import_guide_splits_rewrites_and_validates(tmp_path):
    src = tmp_path / "guide.md"
    src.write_text(FIXTURE_GUIDE, encoding="utf-8")
    out_dir = tmp_path / "wiki" / "guide"

    files = import_guide_mod.import_guide(src, out_dir, last_updated="2026-12-13")

    # Parts 2, 16, 18 + index + practice/index + practice-01 + practice-12 = 7 files
    assert len(files) == 7
    assert (out_dir / "guide-02-transformers.md").exists()
    assert (out_dir / "guide-16-coding-drills.md").exists()
    assert (out_dir / "guide-18-rapid-fire-qa.md").exists()
    assert (out_dir / "practice" / "practice-01-core-llm.md").exists()
    assert (out_dir / "practice" / "practice-12-design-rounds.md").exists()

    p2 = (out_dir / "guide-02-transformers.md").read_text(encoding="utf-8")
    assert '<a id="sec-2-1"></a>' in p2
    assert "[7.3](guide-07-inference-serving.md#sec-7-3)" in p2
    assert "[7.1](guide-07-inference-serving.md#sec-7-1), [16.6](guide-16-coding-drills.md#sec-16-6)" in p2
    assert "[Part 2](guide-02-transformers.md), [Part 5](guide-05-post-training.md)" in p2
    assert "# Part 99 — Comment inside code block must NOT split" in p2
    assert "(→" not in p2

    p16 = (out_dir / "guide-16-coding-drills.md").read_text(encoding="utf-8")
    assert "<summary>Show reference implementation</summary>" in p16

    p18 = (out_dir / "guide-18-rapid-fire-qa.md").read_text(encoding="utf-8")
    assert "<summary>Show answer</summary>" in p18
    assert "To prevent softmax saturation." in p18

    pr1 = (out_dir / "practice" / "practice-01-core-llm.md").read_text(encoding="utf-8")
    assert '<a id="q-1"></a>' in pr1
    assert "[2.1–2.3](../guide-02-transformers.md#sec-2-1)" in pr1
    assert "[20.12 Q36](practice-12-design-rounds.md#q-36)" in pr1
    assert "<summary>Show answer</summary>" in pr1

    # Every generated page has valid frontmatter
    for path in files:
        fm = validate_wiki.frontmatter(path.read_text(encoding="utf-8"))
        assert fm is not None
        for req in validate_wiki.REQUIRED_FIELDS:
            assert req in fm, f"{path.name} missing {req}"

    # Idempotence: second run produces identical content
    first_snapshot = {p: p.read_text(encoding="utf-8") for p in files}
    import_guide_mod.import_guide(src, out_dir, last_updated="2026-12-13")
    second_snapshot = {p: p.read_text(encoding="utf-8") for p in files}
    assert first_snapshot == second_snapshot
