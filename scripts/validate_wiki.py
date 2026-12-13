#!/usr/bin/env python3
"""validate_wiki.py — wiki integrity gate (docs/dev/interview-agent-spec.md §5.4).

Checks:
  1. Frontmatter schema on wiki/{concepts,system-design,companies,guide}/ pages
     (required fields, valid relevance/status, date format)            → ERROR
  2. No placeholder text in `status: current` pages                    → ERROR
  3. Link integrity: every [[wiki-link]] resolves to an existing page  → WARN
     (ERROR with --strict), ignoring fenced/inline code blocks
  4. Index coverage: concept pages referenced from wiki/index.md       → WARN
  5. No-deletion: with --base REF, no wiki page deleted vs that ref    → ERROR

Exit code 1 on any error, 0 otherwise. Run by CI on every PR and by
MAINTAIN before opening a PR.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKI_DIR = REPO_ROOT / "wiki"

SCHEMA_DIRS = ("concepts", "system-design", "companies", "guide")
REQUIRED_FIELDS = ("title", "tags", "related", "sources", "relevance",
                   "last_updated", "status")
VALID_RELEVANCE = {"high", "medium", "low"}
VALID_STATUS = {"current", "outdated", "stub"}
ROOT_SKIP_NAMES = {"index.md", "log.md"}

PLACEHOLDER_PATTERNS = (
    ("<!-- to be filled -->", "placeholder comment '<!-- to be filled -->'"),
    ("| ... | ... |", "placeholder table row '| ... | ... |'"),
    ("Common use cases and when to apply", "stub template bullet"),
)

INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1")


def frontmatter(text: str) -> dict[str, str] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end == -1:
        return None
    fields: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" not in line or line.startswith((" ", "\t", "#")):
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


def strip_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans before link scanning."""
    out: list[str] = []
    in_fence = False
    fence_char = ""
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            ch = stripped[0]
            if not in_fence:
                in_fence = True
                fence_char = ch
            elif ch == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue
        out.append(INLINE_CODE_RE.sub("", line))
    return "\n".join(out)


def check_frontmatter(errors: list[str]) -> None:
    for sub in SCHEMA_DIRS:
        d = WIKI_DIR / sub
        if not d.is_dir():
            continue
        for path in sorted(d.rglob("*.md")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            fm = frontmatter(path.read_text(encoding="utf-8"))
            if fm is None:
                errors.append(f"{rel}: missing frontmatter block")
                continue
            for field in REQUIRED_FIELDS:
                if field not in fm:
                    errors.append(f"{rel}: missing frontmatter field '{field}'")
            relevance = fm.get("relevance", "")
            if relevance and relevance not in VALID_RELEVANCE \
                    and not relevance.isdigit():
                errors.append(f"{rel}: relevance '{relevance}' not in "
                              f"{sorted(VALID_RELEVANCE)}")
            status = fm.get("status", "")
            if status and status not in VALID_STATUS:
                errors.append(f"{rel}: status '{status}' not in "
                              f"{sorted(VALID_STATUS)}")
            updated = fm.get("last_updated", "")
            if updated and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", updated):
                errors.append(f"{rel}: last_updated '{updated}' is not "
                              "YYYY-MM-DD")


def check_no_placeholders(errors: list[str]) -> None:
    for sub in SCHEMA_DIRS:
        d = WIKI_DIR / sub
        if not d.is_dir():
            continue
        for path in sorted(d.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            fm = frontmatter(text)
            if not fm or fm.get("status") != "current":
                continue
            body = strip_code(text)
            rel = path.relative_to(REPO_ROOT).as_posix()
            for needle, desc in PLACEHOLDER_PATTERNS:
                if needle in body:
                    errors.append(
                        f"{rel}: status is 'current' but contains {desc}"
                    )


def all_pages() -> list[Path]:
    pages: list[Path] = []
    for p in WIKI_DIR.rglob("*.md"):
        if p.parent == WIKI_DIR and p.name in ROOT_SKIP_NAMES:
            continue
        pages.append(p)
    return pages


def check_links(warnings: list[str]) -> None:
    slugs = {p.stem.lower() for p in all_pages() if p.name != "index.md"}
    for path in sorted(all_pages()) + [WIKI_DIR / "index.md"]:
        if not path.exists():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = strip_code(path.read_text(encoding="utf-8"))
        for link in re.findall(r"\[\[([^\]|#]+)", text):
            slug = link.strip().removesuffix(".md").lower()
            if slug and slug not in slugs:
                warnings.append(f"{rel}: broken link [[{slug}]]")


def check_index_coverage(warnings: list[str]) -> None:
    index_path = WIKI_DIR / "index.md"
    if not index_path.exists():
        warnings.append("wiki/index.md missing")
        return
    index = index_path.read_text(encoding="utf-8").lower()
    for path in sorted((WIKI_DIR / "concepts").glob("*.md")):
        slug = path.stem.lower()
        if f"[[{slug}]]" not in index and slug not in index:
            warnings.append(f"wiki/concepts/{path.name}: not referenced in "
                            "wiki/index.md")


def check_no_deletion(base: str, errors: list[str]) -> None:
    result = subprocess.run(
        ["git", "diff", "--name-status", f"{base}...HEAD", "--", "wiki/"],
        cwd=REPO_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        errors.append(f"git diff vs '{base}' failed: {result.stderr.strip()}")
        return
    for line in result.stdout.splitlines():
        if line.startswith("D\t"):
            errors.append(f"wiki page deleted vs {base}: {line.split(chr(9))[1]}"
                          " (MAINTAIN must never delete pages)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate wiki integrity")
    parser.add_argument("--base", default=None,
                        help="Git ref for the no-deletion check, e.g. origin/main")
    parser.add_argument("--strict", action="store_true",
                        help="Treat warnings (broken links, index gaps) as errors")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    check_frontmatter(errors)
    check_no_placeholders(errors)
    check_links(warnings)
    check_index_coverage(warnings)
    if args.base:
        check_no_deletion(args.base, errors)

    if args.strict:
        errors.extend(warnings)
        warnings = []

    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"ERROR {e}")
    print(f"\nvalidate_wiki: {len(errors)} error(s), {len(warnings)} warning(s) "
          f"across {len(all_pages())} pages.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
