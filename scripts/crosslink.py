#!/usr/bin/env python3
"""Maintain idempotent two-way links between wiki/guide/ and wiki/{concepts,system-design}/.

Driven by scripts/crosslink_map.yaml. Edits ONLY content between
<!-- crosslink:start --> and <!-- crosslink:end --> markers (plus `related:`
frontmatter on wiki/guide/ chapters).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import import_guide as ig  # noqa: E402

DEFAULT_MAP = SCRIPTS_DIR / "crosslink_map.yaml"
DEFAULT_WIKI = REPO_ROOT / "wiki"

START_MARKER = "<!-- crosslink:start -->"
END_MARKER = "<!-- crosslink:end -->"
MARKER_BLOCK_RE = re.compile(
    r"\n?<!-- crosslink:start -->.*?<!-- crosslink:end -->\n?",
    flags=re.DOTALL,
)


def section_to_wikilink(sec_id: str) -> str | None:
    """Convert '7.4' -> '[[guide-07-inference-serving#sec-7-4]]'."""
    m = re.fullmatch(r"(\d+)\.(\d+)", sec_id.strip())
    if not m:
        return None
    part_num, sec_num = int(m.group(1)), int(m.group(2))
    spec = ig.PART_SPECS.get(part_num)
    if not spec:
        return None
    return f"[[{spec.slug}#sec-{part_num}-{sec_num}]]"


def _find_concept_page(wiki_dir: Path, slug: str) -> Path | None:
    for sub in ("concepts", "system-design"):
        candidate = wiki_dir / sub / f"{slug}.md"
        if candidate.exists():
            return candidate
    return None


def update_concept_page(text: str, guide_secs: list[str], practice: str | None) -> str:
    """Insert or update the Revise callout directly after the ## TL;DR section."""
    links: list[str] = []
    for sec in guide_secs:
        wl = section_to_wikilink(sec)
        if wl:
            links.append(wl)
    if practice:
        links.append(f"[[{practice}]]")
    if not links:
        return text

    block = f"{START_MARKER}\n> **Revise:** {' · '.join(links)}\n{END_MARKER}"

    if START_MARKER in text and END_MARKER in text:
        return re.sub(
            r"<!-- crosslink:start -->.*?<!-- crosslink:end -->",
            block,
            text,
            count=1,
            flags=re.DOTALL,
        )

    # Insert right before the first ## heading AFTER ## TL;DR
    tldr_match = re.search(r"^##\s+TL;DR\b.*$", text, flags=re.MULTILINE)
    if not tldr_match:
        return text.rstrip() + "\n\n" + block + "\n"

    after_tldr = tldr_match.end()
    next_h2 = re.search(r"^##\s+", text[after_tldr:], flags=re.MULTILINE)
    if next_h2:
        insert_pos = after_tldr + next_h2.start()
        before = text[:insert_pos].rstrip()
        after = text[insert_pos:].lstrip("\n")
        return f"{before}\n\n{block}\n\n{after}"

    return text.rstrip() + "\n\n" + block + "\n"


def update_guide_page(text: str, sec_to_concepts: dict[str, list[str]]) -> str:
    """Insert/update per-section Deep dives blocks and related: frontmatter on a guide chapter."""
    all_concepts = sorted({c for cs in sec_to_concepts.values() for c in cs})
    if not all_concepts:
        return text

    # 1. Update related: in YAML frontmatter
    if text.startswith("---\n"):
        fm_end = text.find("\n---", 4)
        if fm_end != -1:
            fm = text[:fm_end]
            rest = text[fm_end:]
            rel_val = ", ".join(f'"[[{c}]]"' for c in all_concepts)
            fm_new, n = re.subn(
                r"^related:\s*.*$",
                f"related: [{rel_val}]",
                fm,
                count=1,
                flags=re.MULTILINE,
            )
            if n:
                text = fm_new + rest

    # 2. Strip any prior crosslink blocks so re-application is purely idempotent
    clean = MARKER_BLOCK_RE.sub("\n", text)
    # Normalize any triple blank lines created by stripping
    clean = re.sub(r"\n{3,}", "\n\n", clean)

    # 3. For each mapped section id ("7.4"), insert Deep dives at the end of that section
    for sec_id, concepts in sorted(sec_to_concepts.items()):
        m_sec = re.fullmatch(r"(\d+)\.(\d+)", sec_id)
        if not m_sec:
            continue
        p, s = m_sec.group(1), m_sec.group(2)
        anchor_pat = re.compile(rf'^<a id="sec-{p}-{s}"></a>\s*$', flags=re.MULTILINE)
        anchor_m = anchor_pat.search(clean)
        if not anchor_m:
            continue

        # Find start of next numbered section or bottom nav separator `---`
        search_from = anchor_m.end()
        boundary = re.search(
            r'^(?:<a id="sec-\d+-\d+"></a>|##\s+|---\s*$)',
            clean[search_from:],
            flags=re.MULTILINE,
        )
        # Skip the heading line immediately after the anchor
        first_nl = clean.find("\n", search_from + 1)
        heading_end = clean.find("\n", first_nl + 1) if first_nl != -1 else len(clean)
        if heading_end == -1:
            heading_end = len(clean)
        boundary = re.search(
            r'^(?:<a id="sec-\d+-\d+"></a>|##\s+|---\s*$)',
            clean[heading_end:],
            flags=re.MULTILINE,
        )

        deep_links = " · ".join(f"[[{c}]]" for c in sorted(set(concepts)))
        block = f"{START_MARKER}\n**Deep dives:** {deep_links}\n{END_MARKER}"

        if boundary:
            pos = heading_end + boundary.start()
            before = clean[:pos].rstrip()
            after = clean[pos:].lstrip("\n")
            clean = f"{before}\n\n{block}\n\n{after}"
        else:
            clean = clean.rstrip() + f"\n\n{block}\n"

    return clean


def run_crosslink(
    map_path: Path = DEFAULT_MAP,
    wiki_dir: Path = DEFAULT_WIKI,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    mapping = yaml.safe_load(map_path.read_text(encoding="utf-8")) or {}

    concept_updated = 0
    guide_by_part: dict[int, dict[str, list[str]]] = {}

    for slug, cfg in sorted(mapping.items()):
        guide_secs = [str(s) for s in (cfg.get("guide") or [])]
        practice = cfg.get("practice")

        concept_path = _find_concept_page(wiki_dir, slug)
        if concept_path is None:
            continue

        # Record reverse mapping only for existing concept pages
        for sec in guide_secs:
            m = re.fullmatch(r"(\d+)\.(\d+)", sec)
            if m:
                p_num = int(m.group(1))
                guide_by_part.setdefault(p_num, {}).setdefault(sec, []).append(slug)

        old = concept_path.read_text(encoding="utf-8")
        new = update_concept_page(old, guide_secs, practice)
        if new != old:
            concept_updated += 1
            if not dry_run:
                concept_path.write_text(new, encoding="utf-8")

    guide_updated = 0
    guide_dir = wiki_dir / "guide"
    for p_num, sec_map in sorted(guide_by_part.items()):
        spec = ig.PART_SPECS.get(p_num)
        if not spec:
            continue
        guide_path = guide_dir / f"{spec.slug}.md"
        if not guide_path.exists():
            continue
        old = guide_path.read_text(encoding="utf-8")
        new = update_guide_page(old, sec_map)
        if new != old:
            guide_updated += 1
            if not dry_run:
                guide_path.write_text(new, encoding="utf-8")

    return {"concepts_updated": concept_updated, "guides_updated": guide_updated}


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply two-way guide <-> concept crosslinks")
    parser.add_argument("--map", default=str(DEFAULT_MAP))
    parser.add_argument("--wiki-dir", default=str(DEFAULT_WIKI))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_crosslink(Path(args.map), Path(args.wiki_dir), dry_run=args.dry_run)
    prefix = "[dry-run] " if args.dry_run else ""
    print(
        f"{prefix}Crosslinked {res['concepts_updated']} concept page(s) and "
        f"{res['guides_updated']} guide chapter(s)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
