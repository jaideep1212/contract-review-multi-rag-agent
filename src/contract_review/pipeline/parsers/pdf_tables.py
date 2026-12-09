"""pdf_tables.py - read the tables of a PDF from its text layer, cell by cell.

hi_res finds tables well, but reads their cells with OCR. In a PDF made by a word processor
the text is also stored in the file itself (the text layer), exactly as written. OCR misreads
what is hard to see - white text on a dark header ("Schedule" became "ese"), large digits,
text close to a cell border - and a misread header changes the meaning of every row.

So for every table hi_res found in a PDF, the table at the same place on the same page is
read from the text layer (pdfplumber). If there is one, its cells replace the OCR text; if
there is none (a scanned page, a picture of a table), the hi_res grid is kept.

Matching: same page, and the two boxes overlap by at least MIN_OVERLAP of the smaller one
(hi_res measures in pixels, pdfplumber in points: the page height converts between them).
Without a box, the words of the two tables must overlap instead.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ["TextTable", "attach_text_layer_tables", "text_layer_tables"]

log = logging.getLogger(__name__)
MIN_OVERLAP = 0.5
MIN_WORD_OVERLAP = 0.6
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class TextTable:
    page: int
    bbox: tuple[float, float, float, float]       # x0, top, x1, bottom in points
    page_height: float
    rows: list[list[str]]


def text_layer_tables(path: str | Path) -> dict[int, list[TextTable]]:
    """page -> its tables from the text layer; empty if pdfplumber is missing or the PDF has
    no text layer."""
    try:
        import pdfplumber
    except ImportError:
        log.info("pdfplumber not installed: PDF table cells come from OCR only")
        return {}
    out: dict[int, list[TextTable]] = {}
    try:
        with pdfplumber.open(str(path)) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                for t in page.find_tables():
                    rows = [[" ".join((c or "").split()) for c in row] for row in t.extract()]
                    rows = [r for r in rows if any(r)]
                    if len(rows) >= 2 and max(len(r) for r in rows) >= 2:   # a real grid
                        out.setdefault(number, []).append(
                            TextTable(number, tuple(t.bbox), float(page.height), rows))
    except Exception as exc:                        # a damaged text layer is not fatal
        log.warning("could not read the text layer of %s: %s", Path(path).name, exc)
        return {}
    return out


def _overlap(a, b) -> float:
    """Shared area as a share of the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (w * h) / smaller if smaller > 0 else 0.0


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _match(el, candidates: list[TextTable]) -> TextTable | None:
    best, best_score = None, 0.0
    for t in candidates:
        if el.bbox is not None and el.page_height:
            scale = t.page_height / el.page_height
            box = tuple(v * scale for v in el.bbox)
            score, needed = _overlap(box, t.bbox), MIN_OVERLAP
        else:
            a, b = _words(el.text), _words(" ".join(" ".join(r) for r in t.rows))
            score = len(a & b) / len(a | b) if a | b else 0.0
            needed = MIN_WORD_OVERLAP
        if score >= needed and score > best_score:
            best, best_score = t, score
    return best


def attach_text_layer_tables(path: str | Path, elements: list) -> list:
    """Give every hi_res Table element its text-layer cells (RawElement.table_rows) where the
    PDF has the same table in its text layer. Other elements are returned unchanged."""
    tables = text_layer_tables(path)
    if not tables:
        return elements
    used: set[int] = set()
    out = []
    for el in elements:
        if el.category == "Table" and el.page in tables:
            free = [t for t in tables[el.page] if id(t) not in used]
            t = _match(el, free)
            if t is not None:
                used.add(id(t))
                el = replace(el, table_rows=t.rows)
        out.append(el)
    return out
