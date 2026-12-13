"""Tests for scripts/crosslink.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location(
    "crosslink", REPO_ROOT / "scripts" / "crosslink.py"
)
crosslink = importlib.util.module_from_spec(spec)
sys.modules["crosslink"] = crosslink
spec.loader.exec_module(crosslink)


def test_crosslink_two_way_and_idempotent(tmp_path):
    wiki = tmp_path / "wiki"
    (wiki / "concepts").mkdir(parents=True)
    (wiki / "guide").mkdir(parents=True)

    concept_path = wiki / "concepts" / "kv-cache.md"
    concept_path.write_text(
        "---\ntitle: \"KV Cache\"\n---\n\n# KV Cache\n\n## TL;DR\nCaches past K and V.\n\n## Intuition\nFast decoding.\n",
        encoding="utf-8",
    )

    guide_path = wiki / "guide" / "guide-07-inference-serving.md"
    guide_path.write_text(
        "---\ntitle: \"Part 7\"\nrelated: []\n---\n\n# Part 7\n\n"
        '<a id="sec-7-3"></a>\n## 7.3 KV cache\n\nMemory formula here.\n\n'
        '<a id="sec-7-4"></a>\n## 7.4 Serving\n\nPagedAttention.\n',
        encoding="utf-8",
    )

    map_path = tmp_path / "map.yaml"
    map_path.write_text(
        "kv-cache:\n  guide: ['7.3']\n  practice: practice-04-inference-serving\n",
        encoding="utf-8",
    )

    res1 = crosslink.run_crosslink(map_path, wiki)
    assert res1 == {"concepts_updated": 1, "guides_updated": 1}

    c_text = concept_path.read_text(encoding="utf-8")
    assert "<!-- crosslink:start -->" in c_text
    assert "> **Revise:** [[guide-07-inference-serving#sec-7-3]] · [[practice-04-inference-serving]]" in c_text
    assert c_text.index("## TL;DR") < c_text.index("<!-- crosslink:start -->") < c_text.index("## Intuition")

    g_text = guide_path.read_text(encoding="utf-8")
    assert 'related: ["[[kv-cache]]"]' in g_text
    assert "**Deep dives:** [[kv-cache]]" in g_text
    assert g_text.index("## 7.3 KV cache") < g_text.index("**Deep dives:** [[kv-cache]]") < g_text.index("## 7.4 Serving")

    # Second run: completely idempotent (0 updates)
    res2 = crosslink.run_crosslink(map_path, wiki)
    assert res2 == {"concepts_updated": 0, "guides_updated": 0}
