"""Lines with position and font -> heading / paragraph / list / figure blocks.

Shared by text-layer PDF pages and OCR'd pages (scans, image files), so both follow the
same paragraph and heading rules.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise

from contract_review.common.models import ImageInfo

from .base import (
    FIGURE_CAPTION,
    HEADING_NUMBER,
    LIST_ITEM,
    SENTENCE_END,
    Block,
    BlockKind,
    ParseConfig,
    heading,
    image_block,
    looks_like_heading_text,
    merge_list_items,
)


@dataclass
class Line:
    text: str
    top: float
    bottom: float
    size: float                 # font size (text layer) or line height (OCR), in points
    page: int
    bold: bool = False
    bold_lead: bool = False     # starts with a bold word (defined terms: "Affiliate means ...")
    segments: list[str] = field(default_factory=list)   # pieces separated by wide gaps
    margin: bool = False        # inside the header/footer band
    ocr: bool = False           # no font info: heading rule falls back to text pattern


def body_font_size(lines: list[Line]) -> float:
    weights: Counter[float] = Counter()
    for ln in lines:
        weights[round(ln.size, 1)] += len(ln.text)
    return weights.most_common(1)[0][0] if weights else 10.0


def _same_size(a: Line, b: Line) -> bool:
    """Text layer: exact font sizes. OCR: line heights wobble with ascenders/descenders."""
    if a.ocr or b.ocr:
        return abs(a.size - b.size) <= 0.25 * max(a.size, b.size)
    return abs(a.size - b.size) < 0.6


def _is_heading(ln: Line, body_size: float, cfg: ParseConfig) -> bool:
    if ln.ocr:
        return looks_like_heading_text(ln.text) and ln.size >= body_size * 1.05
    return ln.bold and ln.size >= body_size * cfg.heading_size_ratio


def _normal_line_gap(lines: list[Line], body_size: float) -> float:
    """Typical space between two lines of the SAME paragraph on this page.

    Lower quartile, not median: on a short page the paragraph breaks would pull a median up
    and merge clauses. Capped at 40% of the body size: a line gap inside a paragraph is never
    bigger than that, which also covers pages where every clause is a single line.
    """
    gaps = sorted(b.top - a.bottom for a, b in pairwise(lines)
                  if _same_size(a, b) and 0 <= b.top - a.bottom < body_size)
    typical = gaps[len(gaps) // 4] if gaps else body_size * 0.3
    return min(typical, body_size * 0.4)


def lines_to_blocks(page_no: int, lines: list[Line], placed: list[tuple[float, Block]],
                    body_size: float, cfg: ParseConfig) -> list[Block]:
    """Group one page's lines into blocks; `placed` are tables/images positioned by their top."""
    normal_gap = _normal_line_gap(lines, body_size)

    items: list[tuple[float, Block]] = list(placed)
    current: list[Line] = []
    kind: BlockKind = "text"
    figure: tuple[float, str, list[str]] | None = None    # (top, caption, labels)

    def flush():
        nonlocal current, kind
        if current:
            items.append((current[0].top, Block(kind, join_lines(current), page_no)))
        current, kind = [], "text"

    def flush_figure():
        nonlocal figure
        if figure:
            top, caption, labels = figure
            block = image_block(ImageInfo(source="vector", caption=caption, labels=labels),
                                page_no)
            if block:
                items.append((top, block))
            figure = None

    prev: Line | None = None
    for ln in lines:
        if _is_heading(ln, body_size, cfg):
            flush()
            flush_figure()
            last = items[-1][1] if items else None
            wrapped = (prev is not None and last is not None and last.kind == "heading"
                       and not HEADING_NUMBER.match(ln.text)    # own number = new heading
                       and _same_size(prev, ln) and ln.top - prev.bottom < normal_gap * 2)
            if wrapped:
                last.text = f"{last.text} {ln.text}"           # heading wrapped over two lines
            else:
                items.append((ln.top, heading(ln.text, page_no, _size_level(ln.size))))
            prev = ln
            continue

        if FIGURE_CAPTION.match(ln.text):                      # drawn diagram with a caption
            flush()
            flush_figure()
            figure = (ln.top, ln.text, [])
            prev = ln
            continue
        if figure is not None:
            if ln.size < body_size * 0.95:                     # labels are smaller than body text
                figure[2].extend(s for s in (ln.segments or [ln.text])
                                 if any(ch.isalpha() for ch in s))      # drop arrows, OCR noise
                prev = ln
                continue
            flush_figure()

        new_paragraph = (
            prev is None
            or ln.top - prev.bottom > normal_gap * cfg.paragraph_gap_ratio
            or not _same_size(ln, prev)
            or (ln.bold_lead and not ln.bold and prev.text.endswith(SENTENCE_END))
            or LIST_ITEM.match(ln.text) is not None
        )
        if new_paragraph:
            flush()
            if LIST_ITEM.match(ln.text):
                kind = "list"
        current.append(ln)
        prev = ln
    flush()
    flush_figure()

    items.sort(key=lambda it: it[0])
    return merge_list_items([blk for _, blk in items])


def _size_level(size: float) -> int:
    """Unnumbered heading level by size (tech docs etc.)."""
    return 1 if size >= 16 else 2 if size >= 12 else 3


def join_lines(lines: list[Line]) -> str:
    text = ""
    for ln in lines:
        if not text:
            text = ln.text
        elif text.endswith("-") and ln.text[:1].islower():
            text += ln.text                       # "long-" + "lead" -> "long-lead"
        else:
            text += " " + ln.text
    return text


def merge_across_pages(blocks: list[Block]) -> list[Block]:
    """A paragraph cut by a page break: no sentence end and the next page starts lowercase."""
    out: list[Block] = []
    for b in blocks:
        last = out[-1] if out else None
        if (last is not None and b.kind == "text" and last.kind == "text"
                and b.page != last.page and not last.text.rstrip().endswith(SENTENCE_END)
                and b.text[:1].islower()):
            last.text = f"{last.text} {b.text}"
        else:
            out.append(b)
    return out
