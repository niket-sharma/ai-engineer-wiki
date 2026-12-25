#!/usr/bin/env python3
"""Recompute wiki page and stub counts and update the header in wiki/index.md."""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKI_DIR = REPO_ROOT / "wiki"
INDEX_PATH = WIKI_DIR / "index.md"
ROOT_SKIP = {"index.md", "log.md", "obsidian-dashboards.md"}


def count_pages(wiki_dir: Path = WIKI_DIR) -> tuple[int, int]:
    total = 0
    stubs = 0
    for path in wiki_dir.rglob("*.md"):
        if path.parent == wiki_dir and path.name in ROOT_SKIP:
            continue
        if path.parent.name == "reports":
            continue
        total += 1
        text = path.read_text(encoding="utf-8")
        if text.startswith("---\n"):
            end = text.find("\n---", 4)
            if end != -1 and re.search(r"^status:\s*stub\s*$", text[4:end], re.MULTILINE):
                stubs += 1
    return total, stubs


def update_index(index_path: Path = INDEX_PATH, wiki_dir: Path = WIKI_DIR) -> str:
    total, stubs = count_pages(wiki_dir)
    header = f"> Last audited: {date.today().isoformat()} | Pages: {total} | Stubs: {stubs}"
    text = index_path.read_text(encoding="utf-8")
    updated, n = re.subn(r"^> Last audited:.*$", header, text, count=1, flags=re.MULTILINE)
    if n == 0:
        updated = text.replace("\n", f"\n\n{header}\n", 1)
    index_path.write_text(updated, encoding="utf-8")
    return header


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recompute wiki page and stub counts in wiki/index.md."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report counts without modifying wiki/index.md",
    )
    args = parser.parse_args()

    if args.check:
        total, stubs = count_pages()
        print(f"Pages: {total} | Stubs: {stubs}")
        return 0

    header = update_index()
    print(f"Updated wiki/index.md: {header}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
