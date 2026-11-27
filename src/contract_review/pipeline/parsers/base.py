"""Shared pieces for every format backend.

Each backend turns a file into a flat list of Blocks in reading order. parse.py then adds the
heading context and builds ParsedElements, so all formats behave the same downstream.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from contract_review.common.models import ImageInfo, TableData

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


# ---------- Config ----------

# Optional vision model hook: (image, context text) -> description, or None.
ImageDescriber = Callable[["PILImage", str], "str | None"]


@dataclass(frozen=True)
class ParseConfig:
    # --- layout (PDF and OCR pages)
    margin_band: float = 0.08            # top/bottom share of the page checked for headers/footers
    repeat_ratio: float = 0.5            # ... dropped if repeating on at least this share of pages
    heading_size_ratio: float = 1.15     # heading = bold and this much bigger than body text
    paragraph_gap_ratio: float = 2.0     # gap > this x normal line gap -> new paragraph
    layout_table_area: float = 0.8       # tables covering most of a page are layout boxes
    skip_front_matter: bool = True       # drop cover/contents before the first numbered heading
    glyph_fixes: dict[str, dict[str, str]] = field(
        default_factory=lambda: {"Symbol": {"\u2021": "\u2265"}}  # Symbol-font >= read as dagger
    )
    # --- OCR (Tesseract)
    ocr_enabled: bool = True
    ocr_lang: str = "eng"
    ocr_dpi: int = 300
    tesseract_cmd: str | None = None     # Windows, if not on PATH:
                                         # r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    min_ocr_confidence: float = 40.0     # words below this are dropped
    scanned_page_min_chars: int = 30     # fewer text-layer characters -> treat page as scanned
    min_image_size_pt: float = 60.0      # smaller pictures are icons/logos: ignored
    detect_image_tables: bool = True     # rebuild table grids inside images (img2table)
    borderless_tables: bool = False      # also look for tables without ruling lines (slower)
    image_describer: ImageDescriber | None = None   # e.g. a vision LLM, for photos without text
    asset_dir: Path | None = None        # save image crops here (knowledge base); None for drafts


@dataclass
class ParseContext:
    """Per-file state handed to backends."""
    config: ParseConfig
    doc_id: str
    path: Path
    warnings: list[str] = field(default_factory=list)
    # Parse another file into blocks with the right backend (email attachments, converted files).
    child: Callable[[Path], list[Block]] | None = None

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


def table_block(table: TableData, page: int | None) -> Block:
    return Block("table", table.to_markdown(), page, table=table)


def image_block(info: ImageInfo, page: int | None) -> Block | None:
    text = info.as_text()
    return Block("image", text, page, image=info) if text else None


# ---------- Patterns ----------

HEADING_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")   # "2.1 Title", "2. Title"
PAGE_MARKER = re.compile(r"\bpage\s+\d+(\s+of\s+\d+)?\b", re.IGNORECASE)
FIGURE_CAPTION = re.compile(r"^(figure|fig\.|image|photo|diagram|chart)\s*\d+", re.IGNORECASE)
TABLE_CAPTION = re.compile(r"^table\s*\d+", re.IGNORECASE)
TOC_TITLE = re.compile(r"^(table of contents|contents)$", re.IGNORECASE)
LIST_ITEM = re.compile(r"^([\u2022\u25aa\u25cf\-\u2013*]|\(?[a-z0-9]{1,3}\))\s+")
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
    """Numbered, short and not a sentence: used where font information is missing."""
    return bool(HEADING_NUMBER.match(text)) and len(text) <= max_len \
        and not text.rstrip().endswith(SENTENCE_END)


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


# ---------- Misc ----------

def merge_list_items(blocks: list[Block]) -> list[Block]:
    """Consecutive list items become one list block."""
    out: list[Block] = []
    for b in blocks:
        if b.kind == "list" and out and out[-1].kind == "list" and out[-1].page == b.page:
            out[-1].text += "\n" + b.text
        else:
            out.append(b)
    return out


def text_to_blocks(text: str, page: int | None = None) -> list[Block]:
    """Plain text (email bodies, .txt): blank-line paragraphs, numbered short lines as headings,
    tab-separated runs as tables."""
    blocks: list[Block] = []
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln.rstrip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        if len(lines) >= 2 and all("\t" in ln for ln in lines):
            table = normalize_table([ln.split("\t") for ln in lines])
            if table:
                blocks.append(table_block(table, page))
                continue
        if looks_like_heading_text(lines[0].strip()):
            blocks.append(heading(lines[0].strip(), page))
            lines = lines[1:]
            if not lines:
                continue
        if all(LIST_ITEM.match(ln.strip()) for ln in lines):
            blocks.extend(Block("list", ln.strip(), page) for ln in lines)
        else:
            blocks.append(Block("text", " ".join(ln.strip() for ln in lines), page))
    return merge_list_items(blocks)
