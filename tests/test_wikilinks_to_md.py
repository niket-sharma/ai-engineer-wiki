"""Tests for scripts/wikilinks_to_md.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "wikilinks_to_md.py"

spec = importlib.util.spec_from_file_location("wikilinks_to_md", SCRIPT)
wikilinks_to_md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wikilinks_to_md)


def _setup_wiki(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    wiki = tmp_path / "wiki"
    (wiki / "concepts").mkdir(parents=True)
    (wiki / "guide").mkdir(parents=True)
    (wiki / "guide" / "practice").mkdir(parents=True)

    (wiki / "concepts" / "kv-cache.md").write_text("# KV Cache\n", encoding="utf-8")
    (wiki / "guide" / "guide-07-inference-serving.md").write_text(
        "# Inference\n", encoding="utf-8"
    )
    (wiki / "guide" / "practice" / "practice-04-inference.md").write_text(
        "# Practice\n", encoding="utf-8"
    )
    return wiki, wikilinks_to_md._build_slug_index(wiki)


def test_cross_directory_and_anchors(tmp_path):
    wiki, idx = _setup_wiki(tmp_path)
    src = wiki / "concepts" / "kv-cache.md"
    text = (
        "See [[guide-07-inference-serving#sec-7-3]] and "
        "[[guide-07-inference-serving#sec-7-3|KV Cache section]] and "
        "[[practice-04-inference]].\n"
    )
    unresolved: list[str] = []
    out = wikilinks_to_md.convert_text(text, src, idx, unresolved)
    assert unresolved == []
    assert "[guide-07-inference-serving#sec-7-3](../guide/guide-07-inference-serving.md#sec-7-3)" in out
    assert "[KV Cache section](../guide/guide-07-inference-serving.md#sec-7-3)" in out
    assert "[practice-04-inference](../guide/practice/practice-04-inference.md)" in out


def test_ignores_code_fences_inline_code_and_frontmatter(tmp_path):
    wiki, idx = _setup_wiki(tmp_path)
    src = wiki / "guide" / "guide-07-inference-serving.md"
    text = (
        "---\n"
        'related: ["[[kv-cache]]"]\n'
        "---\n\n"
        "Inline `torch.tensor([[next_id]])` stays untouched.\n\n"
        "```python\n"
        "ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)\n"
        "```\n\n"
        "Real link: [[kv-cache]].\n"
    )
    unresolved: list[str] = []
    out = wikilinks_to_md.convert_text(text, src, idx, unresolved)
    assert unresolved == []
    assert 'related: ["[[kv-cache]]"]' in out
    assert "Inline `torch.tensor([[next_id]])` stays untouched." in out
    assert "torch.tensor([[next_id]])" in out
    assert "Real link: [kv-cache](../concepts/kv-cache.md)." in out


def test_unresolved_link_warns_and_renders_bold(tmp_path):
    wiki, idx = _setup_wiki(tmp_path)
    src = wiki / "concepts" / "kv-cache.md"
    unresolved: list[str] = []
    out = wikilinks_to_md.convert_text("See [[missing-page]].\n", src, idx, unresolved)
    assert out == "See **missing-page**.\n"
    assert len(unresolved) == 1
    assert "missing-page" in unresolved[0]
