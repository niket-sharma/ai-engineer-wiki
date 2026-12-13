#!/usr/bin/env python3
"""Import Part 20 (595 questions) and Part 18 (80 rapid-fire Q&A) into wiki/qa/.

Produces L1/L2/L3 Q&A files consumable by agent/interview.py::parse_qa_bank
for offline (--no-llm) and adaptive mock interviews.

Deduplicates against existing human-written wiki/qa/*.md files (normalized
token Jaccard >= 0.8) without ever modifying existing files. Idempotent.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import import_guide as ig  # noqa: E402

DEFAULT_INPUT = REPO_ROOT / "raw" / "guide" / "ai-engineering-interview-revision-guide.md"
DEFAULT_QA_DIR = REPO_ROOT / "wiki" / "qa"
DEFAULT_LAST_UPDATED = "2026-12-13"
SOURCE_REL = "raw/guide/ai-engineering-interview-revision-guide.md"


@dataclass(frozen=True)
class QASectionSpec:
    sub_num: int
    filename: str
    title: str
    tags: tuple[str, ...]
    related: tuple[str, ...]


QA_SECTIONS: dict[int, QASectionSpec] = {
    1: QASectionSpec(
        1, "llm-core-concepts-qa.md", "Core LLM Concepts Q&A",
        ("qa", "llm", "transformers", "architecture", "attention"),
        ("transformer-architecture", "attention-mechanism", "positional-encoding", "flash-attention"),
    ),
    2: QASectionSpec(
        2, "prompting-context-qa.md", "Prompting & Context Engineering Q&A",
        ("qa", "prompting", "context-engineering", "structured-output"),
        ("prompt-engineering", "chain-of-thought", "structured-output"),
    ),
    3: QASectionSpec(
        3, "fine-tuning-alignment-qa.md", "Fine-Tuning & Alignment Q&A",
        ("qa", "fine-tuning", "alignment", "rlhf", "dpo", "grpo", "lora"),
        ("lora-qlora", "rlhf", "dpo", "grpo", "ppo"),
    ),
    4: QASectionSpec(
        4, "inference-serving-qa.md", "Inference, Serving & Scale Q&A",
        ("qa", "inference", "serving", "kv-cache", "quantization", "batching"),
        ("kv-cache", "paged-attention", "continuous-batching", "speculative-decoding", "quantization", "tensor-parallelism"),
    ),
    5: QASectionSpec(
        5, "rag-retrieval-qa.md", "Retrieval & RAG Q&A",
        ("qa", "rag", "retrieval", "chunking", "reranking"),
        ("rag-systems", "chunking-strategies", "hybrid-search", "reranking", "query-rewriting", "agentic-rag"),
    ),
    6: QASectionSpec(
        6, "embeddings-vector-search-qa.md", "Embeddings & Vector Search Q&A",
        ("qa", "embeddings", "vector-databases", "retrieval", "bm25"),
        ("embedding-models", "embedding-evaluation", "vector-databases", "bm25-and-sparse-retrieval"),
    ),
    7: QASectionSpec(
        7, "agents-tool-use-qa.md", "Agents & Tool Use Q&A",
        ("qa", "agents", "tool-use", "mcp", "function-calling"),
        ("agent-architectures", "agent-memory", "multi-agent-systems", "tool-use", "function-calling", "mcp-protocol", "langgraph-agents"),
    ),
    8: QASectionSpec(
        8, "multimodal-voice-qa.md", "Vision, Speech & Multimodal Q&A",
        ("qa", "multimodal", "vision", "speech", "reasoning"),
        ("transformer-architecture", "embedding-models", "attention-mechanism"),
    ),
    9: QASectionSpec(
        9, "evaluation-qa.md", "Measuring Quality & Evaluation Q&A",
        ("qa", "evaluation", "rag-evaluation", "agent-evaluation", "ab-testing"),
        ("llm-evaluation", "rag-evaluation", "agent-evaluation", "offline-vs-online-eval", "ab-testing"),
    ),
    10: QASectionSpec(
        10, "safety-governance-qa.md", "Safety, Privacy & Governance Q&A",
        ("qa", "safety", "security", "guardrails", "prompt-injection"),
        ("safety-and-guardrails", "prompt-injection", "interpretability"),
    ),
    11: QASectionSpec(
        11, "production-llmops-qa.md", "Running LLMs in Production (LLMOps) Q&A",
        ("qa", "llmops", "production", "observability", "cost-optimization"),
        ("observability-llm", "cost-optimization", "model-routing", "model-monitoring", "llm-serving-infra"),
    ),
    12: QASectionSpec(
        12, "design-rounds-qa.md", "LLM System Design Rounds Q&A",
        ("qa", "system-design", "architecture", "rag", "serving"),
        ("rag-pipeline-design", "llm-serving-infra", "search-system-design", "embedding-service-design", "recommendation-system-design"),
    ),
    13: QASectionSpec(
        13, "coding-qa.md", "Hands-On AI Engineering Coding Q&A",
        ("qa", "coding", "pytorch", "algorithms", "rag", "agents"),
        ("pytorch-internals", "attention-mechanism", "lora-qlora", "dpo", "rag-systems"),
    ),
    14: QASectionSpec(
        14, "judgment-behavioral-qa.md", "Judgment & Behavioral Q&A",
        ("qa", "behavioral", "judgment", "leadership"),
        ("llm-evaluation", "cost-optimization", "safety-and-guardrails"),
    ),
}

RAPID_FIRE_FILE = "rapid-fire-qa.md"
GENERATED_FILENAMES = {s.filename for s in QA_SECTIONS.values()} | {RAPID_FIRE_FILE}

L1_PREFIX_RE = re.compile(r"^(?:what is|what does|what are|name|define)\b", re.IGNORECASE)
SCENARIO_RE = re.compile(r"^scenario\s*:", re.IGNORECASE)
EXISTING_Q_RE = re.compile(r"^###\s+Q\d+[.):]?\s*(.+)$")


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def classify_level(question: str, sub_num: int) -> str:
    """Assign L1/L2/L3 according to Phase 3 rules."""
    if sub_num == 13:
        return "L2"
    if sub_num == 12 or SCENARIO_RE.match(question.strip()):
        return "L3"
    if L1_PREFIX_RE.match(question.strip()):
        return "L1"
    return "L2"


def rewrite_xrefs_to_wikilinks(text: str) -> str:
    """Convert (→ ...) refs into [[guide-XX#sec-Y-Z]] wikilinks outside code fences."""

    def _replace_match(m: re.Match[str]) -> str:
        raw = m.group(1).strip()
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        links: list[str] = []
        expect_part_num = False

        for tok in tokens:
            q_match = re.fullmatch(r"20\.(\d+)\s+Q(\d+)", tok)
            if q_match:
                sub = int(q_match.group(1))
                q_num = int(q_match.group(2))
                pspec = ig.PRACTICE_SPECS.get(sub)
                links.append(f"[[{pspec.slug}#q-{q_num}]]" if pspec else tok)
                expect_part_num = False
                continue

            p_match = re.fullmatch(r"Part\s+(\d+)", tok)
            if p_match:
                p_num = int(p_match.group(1))
                spec = ig.PART_SPECS.get(p_num)
                links.append(f"[[{spec.slug}]]" if spec else tok)
                expect_part_num = True
                continue

            if expect_part_num and re.fullmatch(r"\d+", tok):
                p_num = int(tok)
                spec = ig.PART_SPECS.get(p_num)
                links.append(f"[[{spec.slug}]]" if spec else tok)
                continue

            range_match = re.fullmatch(r"(\d+)\.(\d+)[–-](\d+)\.(\d+)", tok)
            if range_match:
                p_num = int(range_match.group(1))
                sec_start = int(range_match.group(2))
                spec = ig.PART_SPECS.get(p_num)
                links.append(f"[[{spec.slug}#sec-{p_num}-{sec_start}]]" if spec else tok)
                expect_part_num = False
                continue

            sec_match = re.fullmatch(r"(\d+)\.(\d+)", tok)
            if sec_match:
                p_num = int(sec_match.group(1))
                sec_num = int(sec_match.group(2))
                if p_num == 20:
                    pspec = ig.PRACTICE_SPECS.get(sec_num)
                    links.append(f"[[{pspec.slug}]]" if pspec else tok)
                else:
                    spec = ig.PART_SPECS.get(p_num)
                    links.append(f"[[{spec.slug}#sec-{p_num}-{sec_num}]]" if spec else tok)
                expect_part_num = False
                continue

            links.append(tok)
            expect_part_num = False

        return f"(see {', '.join(links)})"

    out: list[str] = []
    for line, in_fence in ig._iter_fence_aware(text.splitlines()):
        out.append(line if in_fence else ig.XREF_RE.sub(_replace_match, line))
    return "\n".join(out)


def load_existing_human_questions(qa_dir: Path) -> list[tuple[str, str]]:
    """Collect (filename, question_text) from hand-written wiki/qa/*.md files."""
    existing: list[tuple[str, str]] = []
    if not qa_dir.is_dir():
        return existing
    for path in sorted(qa_dir.glob("*.md")):
        if path.name in GENERATED_FILENAMES:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            m = EXISTING_Q_RE.match(line)
            if m:
                existing.append((path.name, m.group(1).strip()))
    return existing


def parse_part20_questions(body: str) -> list[tuple[int, str, str]]:
    """Return [(q_num, q_text, answer_md), ...] preserving code fences."""
    items: list[tuple[int, str, list[str]]] = []
    current: tuple[int, str, list[str]] | None = None

    for line, in_fence in ig._iter_fence_aware(body.splitlines()):
        if not in_fence:
            m = ig.PRACTICE_Q_RE.match(line)
            if m:
                if current is not None:
                    items.append(current)
                current = (int(m.group(1)), m.group(2).strip(), [])
                continue
        if current is not None:
            current[2].append(line)

    if current is not None:
        items.append(current)

    return [(n, q, "\n".join(ans).strip()) for n, q, ans in items]


def parse_part18_questions(body: str) -> list[tuple[int, str, str]]:
    """Return [(q_num, q_text, answer_md), ...] from Part 18 Rapid-Fire Q&A."""
    items: list[tuple[int, str, str]] = []
    for line, in_fence in ig._iter_fence_aware(body.splitlines()):
        if in_fence:
            continue
        m = ig.RAPID_FIRE_ITEM_RE.match(line)
        if m:
            items.append((int(m.group(1)), m.group(2).strip(), m.group(3).strip()))
    return items


def _render_qa_file(
    title: str,
    tags: tuple[str, ...],
    related: tuple[str, ...],
    grouped: dict[str, list[tuple[int, str, str]]],
    last_updated: str,
    note: str = "",
) -> str:
    tag_str = ", ".join(tags)
    rel_str = ", ".join(f'"[[{slug}]]"' for slug in related)
    lines: list[str] = [
        "---",
        f'title: "{title}"',
        f"tags: [{tag_str}]",
        f"related: [{rel_str}]",
        f'sources: ["{SOURCE_REL}"]',
        f"last_updated: {last_updated}",
        "---",
        "",
        f"# {title}",
        "",
    ]
    if note:
        lines.extend([note, ""])

    level_labels = {
        "L1": "L1 — Foundations & Recall",
        "L2": "L2 — Applied & Mechanism",
        "L3": "L3 — Scenarios & System Design",
    }

    for lvl in ("L1", "L2", "L3"):
        qs = grouped.get(lvl, [])
        if not qs:
            continue
        lines.extend(["---", "", f"## {level_labels[lvl]}", ""])
        for q_num, q_text, ans in qs:
            lines.append(f"### Q{q_num}. {q_text}")
            lines.append("")
            if ans.lstrip().startswith(("```", "~~~", "-", "1.")):
                lines.append("**A:**")
                lines.append("")
                lines.append(ans)
            else:
                lines.append(f"**A:** {ans}")
            lines.extend(["", "---", ""])

    return "\n".join(lines).rstrip() + "\n"


def import_question_bank(
    input_path: Path = DEFAULT_INPUT,
    qa_dir: Path = DEFAULT_QA_DIR,
    *,
    last_updated: str = DEFAULT_LAST_UPDATED,
    dedupe_threshold: float = 0.8,
    dry_run: bool = False,
) -> dict:
    """Import Part 20 + Part 18 into wiki/qa/ and return summary stats."""
    raw_text = input_path.read_text(encoding="utf-8")
    _, parts = ig.split_parts(raw_text)
    existing = load_existing_human_questions(qa_dir)

    written: dict[Path, str] = {}
    per_file_counts: dict[str, dict[str, int]] = {}
    skipped: list[tuple[str, int, str, str]] = []

    def _is_duplicate(q_text: str) -> str | None:
        for fname, existing_q in existing:
            if jaccard(q_text, existing_q) >= dedupe_threshold:
                return f"{fname}: {existing_q}"
        return None

    # 1. Part 20 (14 sections)
    if 20 in parts:
        _, sections = ig.split_practice(parts[20][1])
        for sub_num in sorted(sections):
            spec = QA_SECTIONS.get(sub_num)
            if not spec:
                continue
            _, body = sections[sub_num]
            raw_qs = parse_part20_questions(body)
            grouped: dict[str, list[tuple[int, str, str]]] = {"L1": [], "L2": [], "L3": []}

            for q_num, q_text, ans in raw_qs:
                dup = _is_duplicate(q_text)
                if dup:
                    skipped.append((spec.filename, q_num, q_text, dup))
                    continue
                lvl = classify_level(q_text, sub_num)
                ans_linked = rewrite_xrefs_to_wikilinks(ans)
                grouped[lvl].append((q_num, q_text, ans_linked))

            practice_slug = ig.PRACTICE_SPECS[sub_num].slug
            note = (
                f"> Imported from `{SOURCE_REL}` (Section 20.{sub_num}). "
                f"For collapsible flashcards, see [[{practice_slug}]]."
            )
            content = _render_qa_file(
                spec.title, spec.tags, spec.related, grouped, last_updated, note=note
            )
            written[qa_dir / spec.filename] = content
            per_file_counts[spec.filename] = {
                "L1": len(grouped["L1"]),
                "L2": len(grouped["L2"]),
                "L3": len(grouped["L3"]),
                "total": sum(len(v) for v in grouped.values()),
            }

    # 2. Part 18 (80 Rapid-Fire Q&A -> L1)
    if 18 in parts:
        rf_qs = parse_part18_questions(parts[18][1])
        rf_grouped: dict[str, list[tuple[int, str, str]]] = {"L1": [], "L2": [], "L3": []}
        for q_num, q_text, ans in rf_qs:
            dup = _is_duplicate(q_text)
            if dup:
                skipped.append((RAPID_FIRE_FILE, q_num, q_text, dup))
                continue
            rf_grouped["L1"].append((q_num, q_text, rewrite_xrefs_to_wikilinks(ans)))

        rf_content = _render_qa_file(
            "Rapid-Fire AI Engineering Q&A (80 Questions)",
            ("qa", "rapid-fire", "transformers", "rag", "agents", "inference", "alignment", "evaluation", "llmops"),
            ("attention-mechanism", "kv-cache", "rag-systems", "lora-qlora", "rlhf", "llm-evaluation"),
            rf_grouped,
            last_updated,
            note=f"> Imported from `{SOURCE_REL}` (Part 18). For active-recall flashcards, see [[guide-18-rapid-fire-qa]].",
        )
        written[qa_dir / RAPID_FIRE_FILE] = rf_content
        per_file_counts[RAPID_FIRE_FILE] = {
            "L1": len(rf_grouped["L1"]),
            "L2": 0,
            "L3": 0,
            "total": len(rf_grouped["L1"]),
        }

    if not dry_run:
        qa_dir.mkdir(parents=True, exist_ok=True)
        for path, content in sorted(written.items()):
            path.write_text(content, encoding="utf-8")

    return {
        "files": len(written),
        "per_file": per_file_counts,
        "total_imported": sum(c["total"] for c in per_file_counts.values()),
        "skipped": skipped,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import revision guide Q&A into wiki/qa/")
    parser.add_argument(
        "input_file",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to raw revision guide markdown",
    )
    parser.add_argument("--qa-dir", default=str(DEFAULT_QA_DIR))
    parser.add_argument("--date", default=DEFAULT_LAST_UPDATED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = import_question_bank(
        Path(args.input_file),
        Path(args.qa_dir),
        last_updated=args.date,
        dry_run=args.dry_run,
    )
    for fname, counts in summary["per_file"].items():
        print(
            f"  {fname:36s} total={counts['total']:3d} "
            f"(L1={counts['L1']:2d}, L2={counts['L2']:2d}, L3={counts['L3']:2d})"
        )
    print(
        f"\nImported {summary['total_imported']} questions across {summary['files']} files; "
        f"skipped {len(summary['skipped'])} duplicate(s)."
    )
    for fname, q_num, q_text, matched in summary["skipped"]:
        print(f"  SKIP {fname} Q{q_num}: {q_text}  [matched {matched}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
