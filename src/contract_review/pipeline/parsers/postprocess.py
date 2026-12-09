"""postprocess.py - unstructured's elements -> our blocks, with the contract-specific fixes.

    backend.py ──► list[RawElement] ──► postprocess.to_blocks() ──► list[Block] ──► parse.py

unstructured reads the file; this module decides what each piece MEANS for contract review:

  1. clean     fix glyphs, drop page headers/footers (labelled ones AND repeating margin text),
               drop stray numbers (page numbers of a contents table, ...)
  2. headings  numbered titles become headings with a clause number; section headings that
               unstructured labels as list items ("3. Manufacturing Terms") are recovered when
               they continue the numbering; in a numbered contract, unnumbered "titles" (figure
               labels, signature lines, cover fields) are text - they must not cut clauses off
               from their section
  3. tables    table HTML -> grid -> TableData (row sentences), caption attached
  4. figures   "Figure N" caption + the short labels drawn under it -> one image block
  5. images    picture elements with their OCR text and caption
  6. context   e-mail envelope, attachments, Excel sheets and PowerPoint slides get headings
  7. joins     list items merged, paragraphs split by a page break rejoined

Pure Python on RawElement: tested without unstructured installed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from contract_review.common.models import ImageInfo

from .backend import RawElement
from .base import (
    FIGURE_CAPTION,
    HEADING_NUMBER,
    PAGE_MARKER,
    SENTENCE_END,
    TABLE_CAPTION,
    Block,
    ParseContext,
    fix_text,
    heading,
    html_table_rows,
    image_block,
    looks_like_heading_text,
    merge_across_pages,
    merge_list_items,
    normalize_table,
    table_block,
)

NOISE = {"Header", "Footer", "PageNumber", "PageBreak"}
STRAY = re.compile(r"^(?:[\d.\s]+|[^\w]+)$")      # bare numbers (page refs) or no letters/digits
                                                  # at all (arrows, bullets, rules)
MIDNIGHT = re.compile(r"\b(\d{4}-\d{2}-\d{2}) 00:00:00\b")   # Excel dates read as datetimes
LABEL_MAX_WORDS = 4
FIGURE_LABEL_BAND = 120.0                          # labels sit at most this far below a caption


def to_blocks(elements: list[RawElement], ctx: ParseContext) -> list[Block]:
    suffix = ctx.path.suffix.lower() if ctx.path else ""
    els = _clean(elements, ctx)
    _warn_about_format(suffix, els, ctx)
    figures, used = _figures(els)
    outline = _outline(els)

    out = _Emitter(ctx, outline)
    slide_titles = _slide_titles(els) if suffix == ".pptx" else {}
    for i, el in enumerate(els):
        if i in used:
            continue
        out.context(el, suffix, slide_titles)
        if i in figures:
            out.add(figures[i])
        elif el.category == "Table":
            out.table(el)
        elif el.category == "Image":
            out.image(el)
        elif el.category in ("Title", "ListItem") or _is_caption(el):
            out.title_or_list(i, el, slide_titles)
        else:
            out.text(el)
    return merge_across_pages(merge_list_items(out.blocks))


# ---------- 1. clean ----------

def _clean(elements: list[RawElement], ctx: ParseContext) -> list[RawElement]:
    cfg = ctx.config
    repeating = _repeating_margin_text(elements, cfg)
    out = []
    for el in elements:
        text = fix_text(" ".join(el.text.split()), cfg)
        if el.category in NOISE or (not text and el.category != "Image"):
            continue                                # an Image may have no text: warned later
        in_margin = _in_margin(el, cfg.margin_band)
        if in_margin and (PAGE_MARKER.search(text) or _norm(text) in repeating):
            continue
        if el.category not in ("Table", "Image") and STRAY.match(text):
            continue
        out.append(_replace(el, text=text))
    return out


def _in_margin(el: RawElement, band: float) -> bool:
    if not el.bbox or not el.page_height:
        return False
    _, top, _, bottom = el.bbox
    return bottom < band * el.page_height or top > (1 - band) * el.page_height


def _norm(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower()).strip()


def _repeating_margin_text(elements: list[RawElement], cfg) -> set[str]:
    """Running headers/footers unstructured did not label: same text in the top/bottom band
    on many pages."""
    pages = {e.page for e in elements if e.page}
    if len(pages) < 2:
        return set()
    seen: dict[str, set[int]] = {}
    for el in elements:
        if _in_margin(el, cfg.margin_band):
            seen.setdefault(_norm(el.text), set()).add(el.page)
    threshold = max(2, cfg.repeat_ratio * len(pages))
    return {t for t, p in seen.items() if len(p) >= threshold}


def _warn_about_format(suffix: str, els: list[RawElement], ctx: ParseContext) -> None:
    if suffix == ".pdf" and ctx.config.partition.strategy != "hi_res":
        ctx.warn(f"PDF read with strategy '{ctx.config.partition.strategy}': tables are not "
                 "extracted as grids (use hi_res)")
    if suffix in (".xlsx", ".xls") and any(e.category == "Table" for e in els):
        ctx.warn("Excel cell formats are not kept (97% is read as 0.97): check numbers")


# ---------- 2. headings ----------

def _number(text: str) -> tuple[int, ...] | None:
    m = HEADING_NUMBER.match(text)
    return tuple(int(p) for p in m.group(1).split(".")) if m else None


def _outline(els: list[RawElement]) -> set[int]:
    """Which numbered titles/list items are the document's real headings.

    Short numbered lines are not always headings: "1 October 2026" on a cover page, "8 hours"
    in a table read cell by cell. Real headings form an outline - 1, 2, 2.1, 2.2, 3, 3.1 ... -
    so we take the LONGEST chain of candidates in which each number continues the previous
    one (longest path, O(n^2) over a few dozen candidates). On a tie the later candidate wins:
    a real heading sits right before its sub-headings, a cover field does not.
    Numbering restarts per file, so e-mail attachments get their own outline.
    """
    accepted: set[int] = set()
    groups: dict[str | None, list[int]] = {}
    for i, el in enumerate(els):
        if el.category in ("Title", "ListItem") and _number(el.text) \
                and looks_like_heading_text(el.text):
            groups.setdefault(el.source_file, []).append(i)
    for candidates in groups.values():
        best = {i: 1 for i in candidates}
        prev: dict[int, int | None] = {i: None for i in candidates}
        for a, i in enumerate(candidates):
            n_i = _number(els[i].text)
            for j in candidates[:a]:
                if _continues(_number(els[j].text), n_i) and best[j] + 1 >= best[i]:
                    best[i], prev[i] = best[j] + 1, j        # ">=": later predecessor wins
        end = max(candidates, key=lambda i: (best[i], -i))
        if best[end] < 2:
            continue                                        # one number is not an outline
        node: int | None = end
        while node is not None:
            accepted.add(node)
            node = prev[node]
    return accepted


MAX_SKIP = 3     # headings unstructured missed: 2.1 -> 4.2 still continues the outline


def _continues(last: tuple[int, ...], new: tuple[int, ...]) -> bool:
    """Can `new` come next after `last` in an outline?

    Exactly next:  3.3 -> 3.4,  3.3 -> 4,  3 -> 3.1.
    With a gap, because unstructured can miss or mislabel a heading: a number may skip ahead
    by up to MAX_SKIP (2.1 -> 4.2), and any new sub-numbers must start low (<= MAX_SKIP).
    Without this, one missed heading would demote every heading after it to text.
    """
    def low(parts: tuple[int, ...]) -> bool:
        return all(1 <= p <= MAX_SKIP for p in parts)

    if new[:len(last)] == last and len(new) > len(last):          # child: 3 -> 3.1
        return low(new[len(last):])
    for k in range(min(len(last), len(new))):                     # sibling or higher level
        if new[:k] == last[:k] and last[k] < new[k] <= last[k] + MAX_SKIP:
            return low(new[k + 1:])
    return False


# ---------- 3./5. captions ----------

def _is_caption(el: RawElement) -> bool:
    return el.category == "FigureCaption" or bool(
        FIGURE_CAPTION.match(el.text) or TABLE_CAPTION.match(el.text))


# ---------- 4. figures ----------

def _figures(els: list[RawElement]) -> tuple[dict[int, Block], set[int]]:
    """A 'Figure N' caption with short labels drawn just below it (a vector diagram):
    one image block. Labels are found by POSITION, not order - unstructured can return a
    label after the page footer."""
    figures: dict[int, Block] = {}
    used: set[int] = set()
    for i, cap in enumerate(els):
        if not FIGURE_CAPTION.match(cap.text) or not cap.bbox:
            continue
        labels = []
        for j, el in enumerate(els):
            if j == i or j in used or el.page != cap.page or not el.bbox:
                continue
            if el.category in ("Table", "Image") or len(el.text.split()) > LABEL_MAX_WORDS:
                continue
            gap = el.bbox[1] - cap.bbox[3]
            if 0 <= gap <= FIGURE_LABEL_BAND and not el.text.endswith(SENTENCE_END) \
                    and any(ch.isalpha() for ch in el.text):            # not arrows/symbols
                labels.append((el.bbox[1] // 10, el.bbox[0], j, el.text))   # rows, then x
        if not labels:
            continue                                        # plain caption: handled later
        labels.sort()
        used.update(j for _, _, j, _ in labels)
        info = ImageInfo(source="vector", caption=cap.text, labels=[t for *_, t in labels])
        figures[i] = image_block(info, cap.page)
    return figures, used


# ---------- 6. context headings ----------

def _slide_titles(els: list[RawElement]) -> dict[int, str]:
    titles: dict[int, str] = {}
    for el in els:
        if el.category == "Title" and el.page and el.page not in titles:
            titles[el.page] = el.text
    return titles


@dataclass
class _Emitter:
    ctx: ParseContext
    outline: set[int]               # indexes of the real numbered headings (see _outline)

    def __post_init__(self) -> None:
        self.blocks: list[Block] = []
        self.base = 0                   # heading levels inside an e-mail/sheet/slide go deeper
        self.numbered = bool(self.outline)
        self.email_done = False
        self.attachment: str | None = None
        self.sheet: str | None = None
        self.slide: int | None = None

    def add(self, block: Block | None) -> None:
        if block is not None:
            self.blocks.append(block)

    # --- context: e-mail, attachments, sheets, slides
    def context(self, el: RawElement, suffix: str, slide_titles: dict[int, str]) -> None:
        if suffix in (".eml", ".msg") and not self.email_done and el.subject is not None:
            self.email_done = True
            self.add(Block("heading", f"Email: {el.subject}", None, level=1))
            meta = "; ".join(f"{k}: {', '.join(v)}" for k, v in
                             (("From", el.sender), ("To", el.recipients)) if v)
            if meta:
                self.add(Block("text", meta, None))
            self.base = 1
        if el.attached_to and el.source_file != self.attachment:
            self.attachment = el.source_file
            self.add(Block("heading", f"Attachment: {el.source_file}", None, level=2))
            self.base = 2
        if suffix in (".xlsx", ".xls") and el.sheet and el.sheet != self.sheet:
            self.sheet = el.sheet
            self.add(Block("heading", f"Sheet: {el.sheet}", el.page, level=1))
            self.base = 1
        if suffix == ".pptx" and el.page and el.page != self.slide:
            self.slide = el.page
            title = slide_titles.get(el.page)
            self.add(Block("heading", f"Slide {el.page}: {title}" if title else
                           f"Slide {el.page}", el.page, level=1))
            self.base = 1

    # --- headings and list items
    def title_or_list(self, i: int, el: RawElement, slide_titles: dict[int, str]) -> None:
        text = el.text
        if self.slide is not None and slide_titles.get(el.page) == text:
            return                                          # already in the slide heading
        if _is_caption(el):
            self._caption(el)
            return
        if self.sheet is not None and el.category == "Title":
            self.add(Block("text", text, el.page))       # Excel: a title cell above a table
            return
        if i in self.outline:
            h = heading(text, el.page)
            h.level += self.base
            self.add(h)
            return
        if el.category == "ListItem":
            self.add(Block("list", text, el.page))
        elif not self.numbered and not text.endswith(SENTENCE_END) and len(text) <= 120:
            self.add(heading(text, el.page, fallback_level=(el.depth or 0) + 1 + self.base))
        else:
            self.add(Block("text", text, el.page))         # label, signature line, cover field

    def text(self, el: RawElement) -> None:
        self.add(Block("text", el.text, el.page))

    # --- captions
    def _caption(self, el: RawElement) -> None:
        """Caption after a table/image: attach it. Otherwise keep it as text for now - the
        next table/image takes it (see _take_caption)."""
        last = self.blocks[-1] if self.blocks else None
        if last is not None and last.kind == "table" and last.table.caption is None \
                and TABLE_CAPTION.match(el.text):
            self.blocks[-1] = table_block(last.table.model_copy(update={"caption": el.text}),
                                          last.page, last.source_image)
        elif last is not None and last.kind == "image" and last.image.caption is None:
            info = last.image.model_copy(update={"caption": el.text})
            last.image, last.text = info, info.as_text()
        else:
            self.add(Block("text", el.text, el.page))

    def _take_caption(self, page: int | None, pattern: re.Pattern | None) -> str | None:
        last = self.blocks[-1] if self.blocks else None
        if last is None or last.kind != "text" or last.page != page:
            return None
        if pattern is not None and not pattern.match(last.text):
            return None
        self.blocks.pop()
        return last.text

    # --- tables and images
    def table(self, el: RawElement) -> None:
        caption = self._take_caption(el.page, TABLE_CAPTION)
        if caption is None and self.sheet is not None:
            caption = self._take_caption(el.page, None)     # Excel: the cell above the table
        table = None
        if el.table_rows:                                   # PDF text layer: exact cells
            grid = [[fix_text(c, self.ctx.config) for c in row] for row in el.table_rows]
            table = normalize_table(grid, caption=caption)
        if table is None and el.table_html:
            from bs4 import BeautifulSoup
            tag = BeautifulSoup(MIDNIGHT.sub(r"\1", el.table_html), "html.parser").find("table")
            grid = html_table_rows(tag) if tag else []
            table = normalize_table(grid, caption=caption) if grid else None
            if table is not None and len({len(r) for r in grid}) > 1:
                where = f" on page {el.page}" if el.page else ""
                self.ctx.warn(f"a table{where} has rows of different lengths: merged cells "
                              "may be misread, check the rows")
        if table is None:
            where = f" on page {el.page}" if el.page else ""
            self.ctx.warn(f"a table{where} came back without its grid: read as text")
            if caption:
                self.add(Block("text", caption, el.page))
            self.add(Block("text", el.text, el.page))
            return
        self.add(table_block(table, el.page, el.image_path))

    def image(self, el: RawElement) -> None:
        caption = self._take_caption(el.page, FIGURE_CAPTION)
        ocr_text = el.text or None
        description = None
        describer = self.ctx.config.image_describer
        if describer and not ocr_text and el.image_path and Path(el.image_path).exists():
            from PIL import Image
            try:
                with Image.open(el.image_path) as img:
                    description = describer(img, caption or "")
            except Exception as exc:
                self.ctx.warn(f"image_describer failed: {exc}")
        info = ImageInfo(source="image", caption=caption, ocr_text=ocr_text,
                         description=description, asset_path=el.image_path)
        block = image_block(info, el.page)
        if block is None:
            where = f" on page {el.page}" if el.page else ""
            self.ctx.warn(f"image{where} has no readable text "
                          "(set ParseConfig.image_describer to describe photos)")
        self.add(block)


def _replace(el: RawElement, **changes) -> RawElement:
    from dataclasses import replace
    return replace(el, **changes)
