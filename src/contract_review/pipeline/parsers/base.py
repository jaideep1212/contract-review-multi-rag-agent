"""Shared pieces for turning unstructured's output into our blocks.

    backend.py ──► list[RawElement] ──► postprocess.py ──► list[Block]
                                             │ uses
                                         base.py  (this file)

What is here: the settings (ParseConfig), the per-file state (ParseContext), the block
type, heading checks, a text fix for a wrongly mapped glyph, and the table cleaner that
turns unstructured's table HTML into a grid whose every row reads on its own.
Depends only on models.py and the backend's PartitionConfig - not on unstructured itself.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from contract_review.common.models import ImageInfo, TableData

from .backend import PartitionConfig

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


# ---------- Config ----------

# Optional vision model hook: (image, context text) -> description, or None.
ImageDescriber = Callable[["PILImage", str], "str | None"]


@dataclass(frozen=True)
class ParseConfig:
    # How unstructured reads the file (strategy, languages, attachments ...).
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    # Headers/footers: unstructured labels most of them. Text inside these top/bottom bands
    # that repeats on at least this share of pages is dropped too (catches the rest).
    margin_band: float = 0.08
    repeat_ratio: float = 0.5
    # Drop cover page and table of contents: everything before the first numbered heading.
    skip_front_matter: bool = True
    # (pattern, replacement) applied to all text. pdfminer reads the Symbol-font ">=" of the
    # template as a double dagger; font names are not visible after unstructured, so the fix
    # is by context: a dagger directly before a number.
    text_fixes: tuple[tuple[str, str], ...] = ((r"\u2021(?=\s*\d)", "\u2265"),)
    image_describer: ImageDescriber | None = None   # e.g. a vision LLM, for photos without text
    asset_dir: Path | None = None   # image crops for the knowledge base; None for drafts


@dataclass
class ParseContext:
    """Per-file state."""
    config: ParseConfig
    doc_id: str
    path: Path | None
    warnings: list[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)


# ---------- Blocks ----------

BlockKind = Literal["heading", "text", "list", "table", "image"]


@dataclass
class Block:
    kind: BlockKind
    text: str
    page: int | None
    level: int = 0                 # headings: 1 = top level
    number: str | None = None      # headings: "2.1"
    table: TableData | None = None
    image: ImageInfo | None = None
    source_image: str | None = None   # saved crop of the table/picture (knowledge base only)


def table_block(table: TableData, page: int | None, source_image: str | None = None) -> Block:
    return Block("table", table.to_markdown(), page, table=table, source_image=source_image)


def image_block(info: ImageInfo, page: int | None) -> Block | None:
    text = info.as_text()
    return Block("image", text, page, image=info, source_image=info.asset_path) if text else None


# ---------- Patterns ----------

HEADING_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")   # "2.1 Title", "2. Title"
PAGE_MARKER = re.compile(r"\bpage\s+\d+(\s+of\s+\d+)?\b", re.IGNORECASE)
FIGURE_CAPTION = re.compile(r"^(figure|fig\.|image|photo|diagram|chart)\s*\d+", re.IGNORECASE)
TABLE_CAPTION = re.compile(r"^table\s*\d+", re.IGNORECASE)
TOC_TITLE = re.compile(r"^(table of contents|contents)$", re.IGNORECASE)
SENTENCE_END = (".", ";", ":", "!", "?")
_NUMERICISH = re.compile(r"^[\s\d.,%\u2265\u2264<>=+\-/€$£:]+$")


def heading(text: str, page: int | None, fallback_level: int = 1) -> Block:
    """Heading block; a leading clause number sets the level ("4.2" -> 2)."""
    text = " ".join(text.split())
    m = HEADING_NUMBER.match(text)
    if m:
        number = m.group(1)
        return Block("heading", m.group(2), page, level=number.count(".") + 1, number=number)
    return Block("heading", text, page, level=fallback_level)


def looks_like_heading_text(text: str, max_len: int = 100) -> bool:
    """Numbered, short and not a sentence. Used to check unstructured's 'Title' guesses:
    '3.3 Forecasts; Capacity' passes, '3. Safety stock shall be rotated ...' does not."""
    return bool(HEADING_NUMBER.match(text)) and len(text) <= max_len \
        and not text.rstrip().endswith(SENTENCE_END)


# ---------- Text fixes ----------

@cache
def _compiled(fixes: tuple[tuple[str, str], ...]) -> tuple[tuple[re.Pattern, str], ...]:
    return tuple((re.compile(p), r) for p, r in fixes)


def fix_text(text: str, config: ParseConfig) -> str:
    for pattern, replacement in _compiled(config.text_fixes):
        text = pattern.sub(replacement, text)
    return text


# ---------- Tables ----------

def clean_cell(value) -> str | None:
    if value is None:
        return None
    return " ".join(str(value).split())


def normalize_table(raw: list[list[str | None]], caption: str | None = None) -> TableData | None:
    """Raw grid -> TableData whose every row can stand alone.

    None marks a cell covered by a merge (pdfplumber, HTML/Excel spans):
      - in the header it repeats the cell to its left (horizontal merge: "Targets" over 2 columns)
      - in data rows it repeats the cell above (vertical merge: one "Severity" for 3 rows)
    """
    rows = [[clean_cell(c) for c in r] for r in raw if r]
    if not rows:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    rows = [r for r in rows if any(c for c in r)]                      # empty rows
    keep = [i for i in range(width) if any(r[i] for r in rows)]        # empty columns
    rows = [[r[i] for i in keep] for r in rows]
    if not rows or not keep:
        return None
    width = len(keep)

    # Header: one row, or two when a group row sits on top of sub-labels:
    #   Severity | Targets  | None          <- "Targets" merged across 2 columns
    #   None     | Response | Resolution    <- "Severity" merged down 2 rows
    # Proof of a two-row header: an explicit merge marker (None) in the first row, or a cell
    # spanning both rows (None below it, or the same text repeated as Excel/Word store merges).
    # Repeated text or an empty corner alone is not enough: that would swallow a data row.
    header_rows = 1
    second = rows[1] if len(rows) > 1 else []
    spans_both = any(b is None or (a and a == b) for a, b in zip(rows[0], second, strict=False))
    merged_group = any(c is None for c in rows[0])
    if (len(rows) >= 3 and (spans_both or merged_group) and any(second)
            and all(c is None or (c and not _NUMERICISH.match(c)) for c in second)):
        header_rows = 2
    header = _fill_right(rows[0])
    if header_rows == 2:
        sub = rows[1]
        header = [f"{a} / {b}" if a and b and a != b else (b or a or "") for a, b in
                  zip(header, sub, strict=True)]
    body = rows[header_rows:]

    # Key-value table ("EFFECTIVE DATE | 1 October 2026"): first row is data, not a header.
    numeric_header = sum(bool(c and _NUMERICISH.match(c)) for c in header) > width / 2
    value_in_header = bool(re.search(r"\d", header[1])) or header[0].endswith(":")
    if width == 2 and (not body or len(header[1]) > 40 or numeric_header or value_in_header):
        body = [_fill_right(rows[0])] + rows[1:] if header_rows == 1 else rows
        return _finish(["Field", "Value"], body, caption, key_value=True)
    if numeric_header or not body:            # no real header: generic column names
        body = rows
        header = [""] * width

    header = [h or f"Column {i + 1}" for i, h in enumerate(header)]
    return _finish(_dedupe(header), body, caption)


def _fill_right(row: list[str | None]) -> list[str]:
    out, last = [], ""
    for c in row:
        last = c if c is not None else last
        out.append(last if c is None else c)
    return out


def _finish(header, body, caption, key_value=False) -> TableData | None:
    filled: list[list[str]] = []
    for r in body:
        prev = filled[-1] if filled else None
        filled.append([(prev[i] if prev else "") if c is None else c for i, c in enumerate(r)])
    filled = [r for r in filled if any(r)]
    if not filled:
        return None
    return TableData(header=header, rows=filled, caption=caption, key_value=key_value)


def _dedupe(header: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for h in header:
        seen[h] = seen.get(h, 0) + 1
        out.append(h if seen[h] == 1 else f"{h} ({seen[h]})")
    return out


def merge_tables(a: TableData, b: TableData) -> TableData | None:
    """Join a table continued on the next page. None if they don't look like one table."""
    if len(a.header) != len(b.header) or a.key_value != b.key_value:
        return None
    rows = list(b.rows)
    if b.header != a.header and not all(h.startswith("Column ") for h in b.header):
        rows = [b.header] + rows          # next page had no repeated header: it was data
    return TableData(header=a.header, rows=a.rows + rows, caption=a.caption,
                     key_value=a.key_value)


def html_table_rows(table_tag) -> list[list[str | None]]:
    """<table> -> grid, expanding colspan/rowspan into None placeholders (see normalize_table)."""
    grid: list[list[str | None]] = []
    pending: dict[tuple[int, int], None] = {}
    for r, tr in enumerate(table_tag.find_all("tr")):
        row: list[str | None] = []
        col = 0
        for cell in tr.find_all(["td", "th"], recursive=False):
            while (r, col) in pending:
                row.append(None)
                col += 1
            colspan = int(cell.get("colspan", 1) or 1)
            rowspan = int(cell.get("rowspan", 1) or 1)
            row.append(cell.get_text(" ", strip=True))
            for _ in range(1, colspan):
                row.append(None)
            for dr in range(1, rowspan):
                for dc in range(colspan):
                    pending[(r + dr, col + dc)] = None
            col += colspan
        while (r, col) in pending:
            row.append(None)
            col += 1
        grid.append(row)
    return grid


# ---------- Lists and page breaks ----------

def merge_list_items(blocks: list[Block]) -> list[Block]:
    """Consecutive list items become one list block (unstructured returns one per item)."""
    out: list[Block] = []
    for b in blocks:
        if b.kind == "list" and out and out[-1].kind == "list" and out[-1].page == b.page:
            out[-1].text += "\n" + b.text
        else:
            out.append(b)
    return out


def merge_across_pages(blocks: list[Block]) -> list[Block]:
    """A paragraph cut by a page break comes back as two elements. Rejoin when the first has
    no sentence end AND the second starts lowercase - both, so two clauses are never glued."""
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
