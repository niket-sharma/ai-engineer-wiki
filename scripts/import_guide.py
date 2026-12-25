#!/usr/bin/env python3
"""Import the AI / LLM Engineering Interview Revision Guide into wiki/guide/.

Splits raw/guide/ai-engineering-interview-revision-guide.md into:
  - wiki/guide/index.md               (goal-oriented study hub + Mermaid map)
  - wiki/guide/guide-01-*.md … 19     (Parts 1–19 with reading-time bar, anchors,
                                       active-recall <details> on Parts 16 & 18)
  - wiki/guide/practice/index.md      (595-question practice hub + attribution)
  - wiki/guide/practice/practice-01-*.md … 14 (active-recall <details> answers)

Idempotent: re-running on the same input produces zero diff.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "raw" / "guide" / "ai-engineering-interview-revision-guide.md"
DEFAULT_OUT_DIR = REPO_ROOT / "wiki" / "guide"
DEFAULT_LAST_UPDATED = "2026-12-13"
SOURCE_REL = "raw/guide/ai-engineering-interview-revision-guide.md"


@dataclass(frozen=True)
class PartSpec:
    num: int
    slug: str
    short_title: str
    tags: tuple[str, ...]
    practice_nums: tuple[int, ...] = ()


@dataclass(frozen=True)
class PracticeSpec:
    num: int
    slug: str
    short_title: str
    tags: tuple[str, ...]
    theory_parts: tuple[int, ...] = ()


PART_SPECS: dict[int, PartSpec] = {
    1: PartSpec(1, "guide-01-ml-foundations", "ML & Deep Learning Foundations", ("guide", "fundamentals", "classic-ml"), (1,)),
    2: PartSpec(2, "guide-02-transformers", "Transformers in Depth", ("guide", "transformers", "architecture"), (1,)),
    3: PartSpec(3, "guide-03-tokenization-embeddings", "Tokenization & Embeddings", ("guide", "tokenization", "embeddings"), (1, 6)),
    4: PartSpec(4, "guide-04-pretraining", "Pretraining at Scale", ("guide", "pretraining", "distributed-training"), (1, 4)),
    5: PartSpec(5, "guide-05-post-training", "Post-training: SFT, RLHF, DPO, GRPO", ("guide", "alignment", "post-training", "rlhf"), (3,)),
    6: PartSpec(6, "guide-06-peft", "Parameter-Efficient Fine-Tuning (PEFT)", ("guide", "peft", "fine-tuning", "lora"), (3,)),
    7: PartSpec(7, "guide-07-inference-serving", "Inference, Decoding & Serving", ("guide", "inference", "serving", "quantization"), (4,)),
    8: PartSpec(8, "guide-08-prompt-context-engineering", "Prompt & Context Engineering", ("guide", "prompting", "context-engineering"), (2,)),
    9: PartSpec(9, "guide-09-rag", "Retrieval-Augmented Generation (RAG)", ("guide", "rag", "retrieval"), (5, 6)),
    10: PartSpec(10, "guide-10-agents", "LLM Agents & Tool Use", ("guide", "agents", "tool-use", "mcp"), (7,)),
    11: PartSpec(11, "guide-11-evaluation", "Evaluation", ("guide", "evaluation"), (9,)),
    12: PartSpec(12, "guide-12-safety-security", "Safety, Security & Responsible AI", ("guide", "safety", "security"), (10,)),
    13: PartSpec(13, "guide-13-llmops", "LLMOps & Production Engineering", ("guide", "llmops", "production"), (11,)),
    14: PartSpec(14, "guide-14-reasoning-multimodal", "Reasoning Models & Multimodality", ("guide", "reasoning", "multimodal"), (8,)),
    15: PartSpec(15, "guide-15-system-design", "LLM System Design Interviews", ("guide", "system-design"), (12,)),
    16: PartSpec(16, "guide-16-coding-drills", "Coding Drills", ("guide", "coding", "algorithms"), (13,)),
    17: PartSpec(17, "guide-17-cheat-sheet", "Formula & Numbers Cheat Sheet", ("guide", "cheatsheet", "formulas"), ()),
    18: PartSpec(18, "guide-18-rapid-fire-qa", "Rapid-Fire Q&A Bank (80 Questions)", ("guide", "qa", "rapid-fire"), ()),
    19: PartSpec(19, "guide-19-behavioral-study-plan", "Behavioral Prep & Study Plan", ("guide", "behavioral", "study-plan"), (14,)),
}

PRACTICE_SPECS: dict[int, PracticeSpec] = {
    1: PracticeSpec(1, "practice-01-core-llm", "Core LLM Concepts", ("guide", "practice", "transformers"), (1, 2, 3, 4)),
    2: PracticeSpec(2, "practice-02-prompting-context", "Prompting and Context", ("guide", "practice", "prompting"), (8,)),
    3: PracticeSpec(3, "practice-03-fine-tuning-alignment", "Fine-Tuning and Alignment", ("guide", "practice", "alignment", "peft"), (5, 6)),
    4: PracticeSpec(4, "practice-04-inference-serving", "Serving Hardware and Scale", ("guide", "practice", "inference", "serving"), (4, 7)),
    5: PracticeSpec(5, "practice-05-rag-retrieval", "Retrieval and RAG", ("guide", "practice", "rag"), (9,)),
    6: PracticeSpec(6, "practice-06-embeddings-vector-search", "Embeddings and Vector Search", ("guide", "practice", "embeddings", "retrieval"), (3, 9)),
    7: PracticeSpec(7, "practice-07-agents-tool-use", "Agents and Tool Use", ("guide", "practice", "agents", "tool-use"), (10,)),
    8: PracticeSpec(8, "practice-08-multimodal-voice", "Vision, Speech and Multimodal", ("guide", "practice", "multimodal"), (14,)),
    9: PracticeSpec(9, "practice-09-evaluation", "Measuring Quality", ("guide", "practice", "evaluation"), (11,)),
    10: PracticeSpec(10, "practice-10-safety-governance", "Safety, Privacy and Governance", ("guide", "practice", "safety"), (12,)),
    11: PracticeSpec(11, "practice-11-production-llmops", "Running LLMs in Production", ("guide", "practice", "llmops", "production"), (13,)),
    12: PracticeSpec(12, "practice-12-design-rounds", "Design Rounds", ("guide", "practice", "system-design"), (15,)),
    13: PracticeSpec(13, "practice-13-coding", "Hands-On Coding", ("guide", "practice", "coding"), (16,)),
    14: PracticeSpec(14, "practice-14-judgment-behavioral", "Judgment and Behavioral", ("guide", "practice", "behavioral"), (19,)),
}

PART_HEADER_RE = re.compile(r"^#\s+Part\s+(\d+)\s+[—–-]\s+(.+)$")
PRACTICE_HEADER_RE = re.compile(r"^##\s+20\.(\d+)\s+(.+)$")
NUM_SUBHEADING_RE = re.compile(r"^(#{2,3})\s+(\d+)\.(\d+)\b(.*)$")
XREF_RE = re.compile(r"\(→\s*([^)]+)\)")
RAPID_FIRE_ITEM_RE = re.compile(r"^(\d+)\.\s+\*\*(.+?)\*\*\s*(.+)$")
PRACTICE_Q_RE = re.compile(r"^\*\*(\d+)\.\s+(.+?)\*\*\s*$")


def _strip_top_yaml(text: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            return text[end + 4 :].lstrip("\n")
    return text


def _iter_fence_aware(lines: list[str]):
    """Yield (line, in_fence) tracking ``` and ~~~ fences."""
    in_fence = False
    fence_char = ""
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            ch = stripped[0]
            if not in_fence:
                in_fence = True
                fence_char = ch
                yield line, True
                continue
            if ch == fence_char:
                in_fence = False
                fence_char = ""
                yield line, True
                continue
        yield line, in_fence


def split_parts(text: str) -> tuple[str, dict[int, tuple[str, str]]]:
    """Split guide into intro + {part_num: (full_title, body_text)}."""
    body = _strip_top_yaml(text)
    intro_lines: list[str] = []
    parts: dict[int, tuple[str, list[str]]] = {}
    current_num: int | None = None

    for line, in_fence in _iter_fence_aware(body.splitlines()):
        if not in_fence:
            m = PART_HEADER_RE.match(line)
            if m:
                current_num = int(m.group(1))
                title = f"Part {current_num} — {m.group(2).strip()}"
                parts[current_num] = (title, [])
                continue
        if current_num is None:
            intro_lines.append(line)
        else:
            parts[current_num][1].append(line)

    out_parts: dict[int, tuple[str, str]] = {}
    for num, (title, lines) in parts.items():
        cleaned = "\n".join(lines).strip()
        # Strip trailing horizontal rules used as part separators
        cleaned = re.sub(r"\n---\s*$", "", cleaned).strip()
        out_parts[num] = (title, cleaned)
    return "\n".join(intro_lines).strip(), out_parts


def split_practice(part20_body: str) -> tuple[str, dict[int, tuple[str, str]]]:
    """Split Part 20 into intro + {sub_num: (title, body)}."""
    intro_lines: list[str] = []
    sections: dict[int, tuple[str, list[str]]] = {}
    current_sub: int | None = None

    for line, in_fence in _iter_fence_aware(part20_body.splitlines()):
        if not in_fence:
            m = PRACTICE_HEADER_RE.match(line)
            if m:
                current_sub = int(m.group(1))
                title = m.group(2).strip()
                sections[current_sub] = (title, [])
                continue
        if current_sub is None:
            intro_lines.append(line)
        else:
            sections[current_sub][1].append(line)

    out: dict[int, tuple[str, str]] = {}
    for sub, (title, lines) in sections.items():
        out[sub] = (title, "\n".join(lines).strip())
    return "\n".join(intro_lines).strip(), out


def _part_link(part_num: int, in_practice: bool) -> str | None:
    spec = PART_SPECS.get(part_num)
    if not spec:
        return None
    prefix = "../" if in_practice else ""
    return f"{prefix}{spec.slug}.md"


def _practice_link(sub_num: int, in_practice: bool) -> str | None:
    spec = PRACTICE_SPECS.get(sub_num)
    if not spec:
        return None
    prefix = "" if in_practice else "practice/"
    return f"{prefix}{spec.slug}.md"


def rewrite_xrefs_with(
    text: str,
    *,
    format_part: Callable[[int, str, str | None], str | None],
    format_practice: Callable[[int, str, int | None], str | None],
) -> str:
    """Rewrite all (→ ...) cross-references outside code fences using custom link formatters.

    - ``format_part(part_num, label, anchor)`` formats a part or section link.
    - ``format_practice(sub_num, label, q_num)`` formats a Part 20 practice/question link.
    """

    def _replace_match(m: re.Match[str]) -> str:
        raw = m.group(1).strip()
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        links: list[str] = []
        expect_part_num = False

        for tok in tokens:
            # Example: "20.12 Q36"
            q_match = re.fullmatch(r"20\.(\d+)\s+Q(\d+)", tok)
            if q_match:
                sub_num, q_num = int(q_match.group(1)), int(q_match.group(2))
                links.append(format_practice(sub_num, f"20.{sub_num} Q{q_num}", q_num) or tok)
                expect_part_num = False
                continue

            # Example: "Part 9" or "Part 2"
            p_match = re.fullmatch(r"Part\s+(\d+)", tok)
            if p_match:
                p_num = int(p_match.group(1))
                links.append(format_part(p_num, f"Part {p_num}", None) or tok)
                expect_part_num = True
                continue

            # Continuation of "Part 2, 5"
            if expect_part_num and re.fullmatch(r"\d+", tok):
                p_num = int(tok)
                links.append(format_part(p_num, f"Part {p_num}", None) or tok)
                continue

            # Section range: "2.1–2.3" or "7.4-7.6"
            range_match = re.fullmatch(r"(\d+)\.(\d+)[–-](\d+)\.(\d+)", tok)
            if range_match:
                p_num, sec_start = int(range_match.group(1)), int(range_match.group(2))
                links.append(format_part(p_num, tok, f"sec-{p_num}-{sec_start}") or tok)
                expect_part_num = False
                continue

            # Single section: "7.3" or "20.5"
            sec_match = re.fullmatch(r"(\d+)\.(\d+)", tok)
            if sec_match:
                p_num, sec_num = int(sec_match.group(1)), int(sec_match.group(2))
                if p_num == 20:
                    links.append(format_practice(sec_num, tok, None) or tok)
                else:
                    links.append(format_part(p_num, tok, f"sec-{p_num}-{sec_num}") or tok)
                expect_part_num = False
                continue

            links.append(tok)
            expect_part_num = False

        return f"(see {', '.join(links)})"

    out_lines: list[str] = []
    for line, in_fence in _iter_fence_aware(text.splitlines()):
        out_lines.append(line if in_fence else XREF_RE.sub(_replace_match, line))
    return "\n".join(out_lines)


def rewrite_xrefs(text: str, *, in_practice: bool) -> str:
    """Convert all (→ ...) cross-references into relative Markdown links."""

    def _fmt_part(part_num: int, label: str, anchor: str | None) -> str | None:
        href = _part_link(part_num, in_practice)
        if not href:
            return None
        return f"[{label}]({href}#{anchor})" if anchor else f"[{label}]({href})"

    def _fmt_practice(sub_num: int, label: str, q_num: int | None) -> str | None:
        href = _practice_link(sub_num, in_practice)
        if not href:
            return None
        return f"[{label}]({href}#q-{q_num})" if q_num is not None else f"[{label}]({href})"

    return rewrite_xrefs_with(text, format_part=_fmt_part, format_practice=_fmt_practice)


def insert_section_anchors(text: str, part_num: int) -> str:
    """Insert <a id="sec-N-M"></a> before numbered headings (and slug anchors on Part 18)."""
    out: list[str] = []
    for line, in_fence in _iter_fence_aware(text.splitlines()):
        if not in_fence:
            m = NUM_SUBHEADING_RE.match(line)
            if m:
                p, s = m.group(2), m.group(3)
                out.append(f'<a id="sec-{p}-{s}"></a>')
                out.append(line)
                continue
            if part_num == 18 and line.startswith("## "):
                slug = re.sub(r"[^a-z0-9]+", "-", line[3:].strip().lower()).strip("-")
                out.append(f'<a id="rf-{slug}"></a>')
                out.append(line)
                continue
        out.append(line)
    return "\n".join(out)


def wrap_coding_drills_active_recall(text: str) -> str:
    """Wrap Part 16 code blocks in collapsible <details> so readers try from memory first."""
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = ""
    current_sec = 0

    for line in lines:
        stripped = line.lstrip()
        if not in_fence:
            m = NUM_SUBHEADING_RE.match(line)
            if m:
                current_sec = int(m.group(3))

        if stripped.startswith(("```", "~~~")):
            ch = stripped[0]
            if not in_fence:
                in_fence = True
                fence_char = ch
                if 1 <= current_sec <= 13:
                    out.append('<details class="qa-answer">')
                    out.append("<summary>Show reference implementation</summary>")
                    out.append("")
                out.append(line)
                continue
            if ch == fence_char:
                in_fence = False
                fence_char = ""
                out.append(line)
                if 1 <= current_sec <= 13:
                    out.append("")
                    out.append("</details>")
                continue

        out.append(line)
    return "\n".join(out)


def wrap_rapid_fire_active_recall(text: str) -> str:
    """Convert Part 18 numbered Q&A items into collapsible active-recall flashcards."""
    out: list[str] = []
    for line, in_fence in _iter_fence_aware(text.splitlines()):
        if not in_fence:
            m = RAPID_FIRE_ITEM_RE.match(line)
            if m:
                q_num, question, answer = m.group(1), m.group(2).strip(), m.group(3).strip()
                out.append(f'<a id="rf-q-{q_num}"></a>')
                out.append(f"**{q_num}. {question}**")
                out.append("")
                out.append('<details class="qa-answer">')
                out.append("<summary>Show answer</summary>")
                out.append("")
                out.append(answer)
                out.append("")
                out.append("</details>")
                out.append("")
                continue
        out.append(line)
    return "\n".join(out).strip()


def format_practice_section(body: str) -> tuple[str, int]:
    """Wrap each Part 20 practice question's answer in <details> and add #q-K anchors."""
    lines = body.splitlines()
    intro_lines: list[str] = []
    questions: list[tuple[int, str, list[str]]] = []
    current: tuple[int, str, list[str]] | None = None

    for line, in_fence in _iter_fence_aware(lines):
        if not in_fence:
            m = PRACTICE_Q_RE.match(line)
            if m:
                if current is not None:
                    questions.append(current)
                current = (int(m.group(1)), m.group(2).strip(), [])
                continue
        if current is None:
            intro_lines.append(line)
        else:
            current[2].append(line)

    if current is not None:
        questions.append(current)

    out: list[str] = []
    intro = "\n".join(intro_lines).strip()
    if intro:
        out.append(intro)
        out.append("")

    for q_num, q_text, ans_lines in questions:
        ans = "\n".join(ans_lines).strip()
        out.append(f'<a id="q-{q_num}"></a>')
        out.append(f"**{q_num}. {q_text}**")
        out.append("")
        out.append('<details class="qa-answer">')
        out.append("<summary>Show answer</summary>")
        out.append("")
        out.append(ans)
        out.append("")
        out.append("</details>")
        out.append("")

    return "\n".join(out).strip(), len(questions)


def _reading_minutes(text: str) -> int:
    words = len(re.findall(r"\S+", text))
    return max(1, math.ceil(words / 220))


def _frontmatter(
    title: str,
    tags: tuple[str, ...],
    last_updated: str,
    related: list[str] | None = None,
) -> str:
    tag_str = ", ".join(tags)
    rel_str = ", ".join(f'"{r}"' for r in (related or []))
    safe_title = title.replace('"', '\\"')
    return (
        "---\n"
        f'title: "{safe_title}"\n'
        "aliases: []\n"
        f"tags: [{tag_str}]\n"
        f"related: [{rel_str}]\n"
        f'sources: ["{SOURCE_REL}"]\n'
        "relevance: high\n"
        f"last_updated: {last_updated}\n"
        "status: current\n"
        "---\n"
    )


def _part_nav_footer(part_num: int, ordered_parts: list[int]) -> str:
    idx = ordered_parts.index(part_num)
    left = (
        f"[← Part {ordered_parts[idx - 1]}]({PART_SPECS[ordered_parts[idx - 1]].slug}.md)"
        if idx > 0
        else "[← Guide Hub](index.md)"
    )
    center = "[Guide Hub](index.md)"
    if idx + 1 < len(ordered_parts):
        nxt = ordered_parts[idx + 1]
        right = f"[Part {nxt} →]({PART_SPECS[nxt].slug}.md)"
    else:
        right = "[Practice Bank →](practice/index.md)"
    return f"\n---\n\n{left} · {center} · {right}\n"


def _practice_nav_footer(sub_num: int, ordered_subs: list[int]) -> str:
    idx = ordered_subs.index(sub_num)
    left = (
        f"[← 20.{ordered_subs[idx - 1]}]({PRACTICE_SPECS[ordered_subs[idx - 1]].slug}.md)"
        if idx > 0
        else "[← Practice Hub](index.md)"
    )
    center = "[Practice Hub](index.md) · [Guide Hub](../index.md)"
    if idx + 1 < len(ordered_subs):
        nxt = ordered_subs[idx + 1]
        right = f"[20.{nxt} →]({PRACTICE_SPECS[nxt].slug}.md)"
    else:
        right = "[Guide Hub →](../index.md)"
    return f"\n---\n\n{left} · {center} · {right}\n"


def _build_guide_index(
    ordered_parts: list[int],
    part_titles: dict[int, str],
    part_minutes: dict[int, int],
    practice_counts: dict[int, int],
    last_updated: str,
) -> str:
    total_q = sum(practice_counts.values())
    total_min = sum(part_minutes.values())

    parts_rows: list[str] = []
    for num in ordered_parts:
        spec = PART_SPECS[num]
        mins = part_minutes[num]
        practice_links = []
        for psub in spec.practice_nums:
            if psub in PRACTICE_SPECS and psub in practice_counts:
                pspec = PRACTICE_SPECS[psub]
                practice_links.append(
                    f"[{pspec.short_title} ({practice_counts[psub]} Qs)](practice/{pspec.slug}.md)"
                )
        p_cell = " · ".join(practice_links) if practice_links else "—"
        parts_rows.append(
            f"| {num} | [{spec.short_title}]({spec.slug}.md) | ~{mins} min | {p_cell} |"
        )

    fm = _frontmatter(
        "AI / LLM Engineering — Interview Revision Guide",
        ("guide", "interview-prep", "hub"),
        last_updated,
    )
    return (
        fm
        + f"""
# AI / LLM Engineering — Interview Revision Guide

> **Structured for fast revision and active recall:** {len(ordered_parts)} topic chapters (~{total_min} min total reading), **80 rapid-fire flashcards**, **14 coding drills**, and **{total_q} practice interview questions** with collapsible answers.
>
> Prefer one file for `Ctrl+F`, offline reading, or printing? Open the **[127-page PDF](../assets/LLM_Engineering_Interview_Guide.pdf)** or view the canonical Markdown source at [`{SOURCE_REL}`](https://github.com/niket-sharma/ai-engineer-wiki/blob/main/{SOURCE_REL}).

---

## Choose Your Study Track

### By time left before your interview

| Time left | Start here | Goal |
|---|---|---|
| **⚡ Night before (45 min)** | [Part 17 Cheat Sheet](guide-17-cheat-sheet.md) → [Part 18 Rapid-Fire Q&A](guide-18-rapid-fire-qa.md) → [Part 19.1 STAR Stories](guide-19-behavioral-study-plan.md#sec-19-1) | Refresh core formulas, numbers, and crisp 30-second answers |
| **🗓️ 2-week sprint** | Days 1–4: [Parts 2](guide-02-transformers.md), [4](guide-04-pretraining.md), [7](guide-07-inference-serving.md) · Days 5–8: [Parts 9](guide-09-rag.md)–[11](guide-11-evaluation.md) · Days 9–14: [Parts 15](guide-15-system-design.md)–[19](guide-19-behavioral-study-plan.md) | High-ROI depth on core architecture, RAG/agents, and design |
| **📅 4-week full prep** | Follow the [Four-Week Study Plan](guide-19-behavioral-study-plan.md#sec-19-4) + 1 [Practice Bank](practice/index.md) section per day | End-to-end mastery + daily active-recall drills |

### By target role

| Role | High-priority chapters | Matching practice banks |
|---|---|---|
| **Applied AI / LLM Engineer** | [8 Prompt/Context](guide-08-prompt-context-engineering.md) · [9 RAG](guide-09-rag.md) · [10 Agents](guide-10-agents.md) · [11 Eval](guide-11-evaluation.md) · [13 LLMOps](guide-13-llmops.md) · [15 System Design](guide-15-system-design.md) | [RAG](practice/practice-05-rag-retrieval.md) · [Agents](practice/practice-07-agents-tool-use.md) · [Eval](practice/practice-09-evaluation.md) · [Design](practice/practice-12-design-rounds.md) |
| **ML / Research Engineer** | [1 ML Foundations](guide-01-ml-foundations.md) · [2 Transformers](guide-02-transformers.md) · [4 Pretraining](guide-04-pretraining.md) · [5 Post-training](guide-05-post-training.md) · [6 PEFT](guide-06-peft.md) · [14 Reasoning](guide-14-reasoning-multimodal.md) | [Core LLM](practice/practice-01-core-llm.md) · [Fine-Tuning](practice/practice-03-fine-tuning-alignment.md) · [Coding](practice/practice-13-coding.md) |
| **Inference / ML Systems Engineer** | [2 Transformers](guide-02-transformers.md) · [4 Pretraining](guide-04-pretraining.md) · [7 Inference & Serving](guide-07-inference-serving.md) · [13 LLMOps](guide-13-llmops.md) · [15.5 Inference Platform](guide-15-system-design.md#sec-15-5) | [Inference & Scale](practice/practice-04-inference-serving.md) · [Production](practice/practice-11-production-llmops.md) |
| **AI Platform / MLOps** | [7 Inference](guide-07-inference-serving.md) · [11 Eval](guide-11-evaluation.md) · [12 Safety](guide-12-safety-security.md) · [13 LLMOps](guide-13-llmops.md) · [15 System Design](guide-15-system-design.md) | [Production](practice/practice-11-production-llmops.md) · [Safety](practice/practice-10-safety-governance.md) · [Design](practice/practice-12-design-rounds.md) |
| **Forward-Deployed / Solutions** | [8 Prompting](guide-08-prompt-context-engineering.md) · [9 RAG](guide-09-rag.md) · [10 Agents](guide-10-agents.md) · [11 Eval](guide-11-evaluation.md) · [19 Behavioral](guide-19-behavioral-study-plan.md) | [Prompting](practice/practice-02-prompting-context.md) · [RAG](practice/practice-05-rag-retrieval.md) · [Judgment](practice/practice-14-judgment-behavioral.md) |

### By interview round

- **Theory & Fundamentals:** [Parts 1–7](guide-01-ml-foundations.md) + [Part 18 Rapid-Fire Q&A](guide-18-rapid-fire-qa.md)
- **Hands-On Coding:** [Part 16 Coding Drills](guide-16-coding-drills.md) (try from memory, then expand) + [20.13 Hands-On Coding](practice/practice-13-coding.md)
- **LLM System Design:** [Part 15 System Design Walkthroughs](guide-15-system-design.md) + [20.12 Design Rounds](practice/practice-12-design-rounds.md)
- **Behavioral & Judgment:** [Part 19 Behavioral Prep](guide-19-behavioral-study-plan.md) + [20.14 Judgment & Behavioral](practice/practice-14-judgment-behavioral.md)

---

## Study Roadmap

```mermaid
flowchart LR
    F["1-3 Foundations: ML, Transformers, Embeddings"] --> T["4-6 Training: Pretraining, RLHF/GRPO, PEFT"]
    F --> I["7 Inference & Serving: KV Cache, Quantization, vLLM"]
    F --> A["8-10 Applied LLM: Prompting, RAG, Agents"]
    T --> P["11-14 Production & Frontier: Eval, Safety, LLMOps, Reasoning"]
    I --> P
    A --> P
    P --> R["15-19 Interview Rounds: System Design, Coding, Cheat Sheet, Rapid-Fire"]
    R --> Q["20 Practice Bank: 595 Active-Recall Questions"]
```

---

## All Chapters

| # | Chapter | Read time | Matching Practice Bank |
|---|---|---|---|
"""
        + "\n".join(parts_rows)
        + f"""

---

## Practice Question Bank ({total_q} Questions)

Jump to the **[Practice Question Bank Hub](practice/index.md)** to drill all 14 topic areas with collapsible active-recall answers, or run an offline mock interview via the CLI:

```bash
cd agent && python cli.py interview --topic rag --no-llm --questions 5
```
"""
    )


def _build_practice_index(
    intro: str,
    ordered_subs: list[int],
    practice_titles: dict[int, str],
    practice_counts: dict[int, int],
    last_updated: str,
) -> str:
    total_q = sum(practice_counts.values())
    rows: list[str] = []
    for sub in ordered_subs:
        spec = PRACTICE_SPECS[sub]
        theory = " · ".join(
            f"[Part {p}](../{PART_SPECS[p].slug}.md)"
            for p in spec.theory_parts
            if p in PART_SPECS
        ) or "—"
        rows.append(
            f"| 20.{sub} | [{spec.short_title}]({spec.slug}.md) | {practice_counts[sub]} | {theory} |"
        )

    fm = _frontmatter(
        f"Practice Question Bank ({total_q} Questions)",
        ("guide", "practice", "qa", "hub"),
        last_updated,
    )
    return (
        fm
        + f"""
# Part 20 — Practice Question Bank ({total_q} Questions)

{intro}

> **Tip for active recall:** Every answer below is collapsed by default. Say your answer out loud (under 60 seconds for conceptual questions; *diagnose → fix by cost → measure* for scenarios), then click **Show answer** to compare.

| Section | Topic | Questions | Review Theory |
|---|---|---|---|
"""
        + "\n".join(rows)
        + "\n\n---\n\n[← Back to Revision Guide Hub](../index.md)\n"
    )


def import_guide(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    last_updated: str = DEFAULT_LAST_UPDATED,
    dry_run: bool = False,
) -> dict[Path, str]:
    """Generate all wiki/guide/ markdown files and return {path: content}."""
    raw_text = input_path.read_text(encoding="utf-8")
    _, parts = split_parts(raw_text)

    ordered_parts = sorted(p for p in parts if p in PART_SPECS)
    practice_intro = ""
    practice_sections: dict[int, tuple[str, str]] = {}
    if 20 in parts:
        practice_intro, practice_sections = split_practice(parts[20][1])
    ordered_subs = sorted(s for s in practice_sections if s in PRACTICE_SPECS)

    files: dict[Path, str] = {}
    practice_counts: dict[int, int] = {}
    practice_titles: dict[int, str] = {}
    part_titles: dict[int, str] = {}
    part_minutes: dict[int, int] = {}

    # 1. Process practice sections first so counts are available for chapter metadata bars
    for sub in ordered_subs:
        spec = PRACTICE_SPECS[sub]
        raw_title, raw_body = practice_sections[sub]
        practice_titles[sub] = raw_title
        body = rewrite_xrefs(raw_body, in_practice=True)
        formatted, q_count = format_practice_section(body)
        practice_counts[sub] = q_count

        theory_links = " · ".join(
            f"[Part {p}: {PART_SPECS[p].short_title}](../{PART_SPECS[p].slug}.md)"
            for p in spec.theory_parts
            if p in PART_SPECS
        )
        meta_bar = (
            f"> **🎯 {q_count} practice questions** · Answer out loud before clicking **Show answer**"
            + (f" · **Review theory:** {theory_links}" if theory_links else "")
        )
        full_title = f"Practice 20.{sub} — {raw_title}"
        fm = _frontmatter(full_title, spec.tags, last_updated)
        content = (
            fm
            + f"\n# {full_title}\n\n{meta_bar}\n\n{formatted}\n"
            + _practice_nav_footer(sub, ordered_subs)
        )
        files[out_dir / "practice" / f"{spec.slug}.md"] = content

    # 2. Process Parts 1–19
    for num in ordered_parts:
        spec = PART_SPECS[num]
        full_title, raw_body = parts[num]
        part_titles[num] = full_title
        body = rewrite_xrefs(raw_body, in_practice=False)
        body = insert_section_anchors(body, num)
        if num == 16:
            body = wrap_coding_drills_active_recall(body)
        elif num == 18:
            body = wrap_rapid_fire_active_recall(body)

        mins = _reading_minutes(raw_body)
        part_minutes[num] = mins

        p_links = [
            f"[{PRACTICE_SPECS[s].short_title} ({practice_counts[s]} Qs)](practice/{PRACTICE_SPECS[s].slug}.md)"
            for s in spec.practice_nums
            if s in practice_counts
        ]
        meta_parts = [f"**⏱ ~{mins} min read**"]
        if p_links:
            meta_parts.append("**Practice:** " + " · ".join(p_links))
        meta_parts.append("[Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)")
        meta_bar = "> " + " · ".join(meta_parts)

        fm = _frontmatter(full_title, spec.tags, last_updated)
        content = (
            fm
            + f"\n# {full_title}\n\n{meta_bar}\n\n{body}\n"
            + _part_nav_footer(num, ordered_parts)
        )
        files[out_dir / f"{spec.slug}.md"] = content

    # 3. Build index pages
    files[out_dir / "index.md"] = _build_guide_index(
        ordered_parts, part_titles, part_minutes, practice_counts, last_updated
    )
    if ordered_subs:
        files[out_dir / "practice" / "index.md"] = _build_practice_index(
            rewrite_xrefs(practice_intro, in_practice=True),
            ordered_subs,
            practice_titles,
            practice_counts,
            last_updated,
        )

    if not dry_run:
        for path, content in sorted(files.items()):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Import revision guide into wiki/guide/")
    parser.add_argument(
        "input_file",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to raw revision guide markdown",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Output directory (default: wiki/guide)",
    )
    parser.add_argument(
        "--date",
        default=DEFAULT_LAST_UPDATED,
        help="YYYY-MM-DD for last_updated frontmatter (default deterministic)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Do not write files")
    args = parser.parse_args()

    files = import_guide(
        Path(args.input_file),
        Path(args.out_dir),
        last_updated=args.date,
        dry_run=args.dry_run,
    )
    mode = "[dry-run] " if args.dry_run else ""
    print(f"{mode}Generated {len(files)} guide files under {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
