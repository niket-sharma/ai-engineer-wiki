#!/usr/bin/env python3
"""Convert Obsidian [[wiki-links]] to standard relative Markdown links for MkDocs.

Supports:
  - [[slug]]
  - [[slug|label]]
  - [[slug#anchor]]
  - [[slug#anchor|label]]

Ignores fenced code blocks (``` / ~~~) and inline code (`...`) so Python
expressions like ``torch.tensor([[next_id]])`` are never altered.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKI_DIR = REPO_ROOT / "wiki"

WIKILINK_RE = re.compile(
    r"\[\[([^\]|#]+?)(?:#([^\]|]+?))?(?:\|([^\]]+?))?\]\]"
)
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1")


def _build_slug_index(wiki_dir: Path) -> dict[str, Path]:
    """Map lowercase non-index page stems to their paths under wiki_dir."""
    index: dict[str, Path] = {}
    for path in sorted(wiki_dir.rglob("*.md")):
        if path.name == "index.md":
            continue
        slug = path.stem.lower()
        index.setdefault(slug, path)
    return index


def convert_wikilink(
    match: re.Match[str],
    source_path: Path,
    slug_index: dict[str, Path],
    unresolved: list[str] | None = None,
) -> str:
    """Convert a single wikilink match into a relative Markdown link."""
    raw_slug = match.group(1).strip()
    anchor = match.group(2).strip() if match.group(2) else ""
    label = match.group(3).strip() if match.group(3) else ""

    slug = raw_slug.removesuffix(".md").lower()
    display = label or (f"{raw_slug}#{anchor}" if anchor else raw_slug)

    target = slug_index.get(slug)
    if target is None:
        if unresolved is not None:
            unresolved.append(f"{source_path.as_posix()}: [[{raw_slug}]]")
        return f"**{display}**"

    rel = os.path.relpath(target, source_path.parent).replace(os.sep, "/")
    if anchor:
        rel = f"{rel}#{anchor}"
    return f"[{display}]({rel})"


def _replace_outside_inline_code(
    line: str,
    source_path: Path,
    slug_index: dict[str, Path],
    unresolved: list[str] | None = None,
) -> str:
    """Replace wikilinks on a single line while leaving inline `code` intact."""
    parts: list[str] = []
    last = 0
    for code_match in INLINE_CODE_RE.finditer(line):
        segment = line[last : code_match.start()]
        parts.append(
            WIKILINK_RE.sub(
                lambda m: convert_wikilink(m, source_path, slug_index, unresolved),
                segment,
            )
        )
        parts.append(code_match.group(0))
        last = code_match.end()
    tail = line[last:]
    parts.append(
        WIKILINK_RE.sub(
            lambda m: convert_wikilink(m, source_path, slug_index, unresolved),
            tail,
        )
    )
    return "".join(parts)


def convert_text(
    text: str,
    source_path: Path,
    slug_index: dict[str, Path],
    unresolved: list[str] | None = None,
) -> str:
    """Convert wikilinks in Markdown text, skipping YAML frontmatter and code fences."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    in_fence = False
    fence_char = ""
    in_frontmatter = False

    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if idx == 0 and stripped.strip() == "---":
            in_frontmatter = True
            out.append(line)
            continue
        if in_frontmatter:
            out.append(line)
            if stripped.strip() == "---":
                in_frontmatter = False
            continue

        if stripped.startswith(("```", "~~~")):
            ch = stripped[0]
            if not in_fence:
                in_fence = True
                fence_char = ch
            elif ch == fence_char:
                in_fence = False
                fence_char = ""
            out.append(line)
            continue

        if in_fence:
            out.append(line)
            continue

        out.append(_replace_outside_inline_code(line, source_path, slug_index, unresolved))

    return "".join(out)


def convert_file(
    path: Path,
    slug_index: dict[str, Path],
    dry_run: bool = False,
    backup: bool = True,
    unresolved: list[str] | None = None,
) -> int:
    text = path.read_text(encoding="utf-8")
    converted = convert_text(text, path, slug_index, unresolved)

    if converted == text:
        return 0

    changes = sum(
        1 for a, b in zip(text.splitlines(), converted.splitlines(), strict=False) if a != b
    )
    rel_display = (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else path.as_posix()
    )
    if dry_run:
        print(f"[dry-run] {rel_display}: {changes} line(s) would change")
        return changes

    if backup:
        shutil.copy2(path, path.with_suffix(".md.bak"))

    path.write_text(converted, encoding="utf-8")
    print(f"Converted {rel_display}: {changes} line(s) changed")
    return changes


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert [[wiki-links]] to Markdown links")
    parser.add_argument("--dry-run", action="store_true", help="Print changes without writing")
    parser.add_argument("--file", help="Convert a single file instead of all wiki/*.md")
    parser.add_argument("--no-backup", action="store_true", help="Skip .bak backup files")
    args = parser.parse_args()

    slug_index = _build_slug_index(WIKI_DIR)
    if args.file:
        files = [Path(args.file).resolve()]
    else:
        files = [
            f
            for f in sorted(WIKI_DIR.rglob("*.md"))
            if not (f.parent == WIKI_DIR and f.name in {"log.md", "obsidian-dashboards.md"})
            and f.parent.name != "reports"
        ]

    unresolved: list[str] = []
    total_changes = 0
    for f in files:
        total_changes += convert_file(
            f,
            slug_index,
            dry_run=args.dry_run,
            backup=not args.no_backup,
            unresolved=unresolved,
        )

    for item in unresolved:
        print(f"WARN  unresolved wikilink: {item}", file=sys.stderr)

    print(f"\nDone. Total lines changed: {total_changes} ({len(unresolved)} unresolved warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
