"""final_contract.py - the report agent writes the final contract from the reviewer's workbook.

    python -m contract_review.retrieval.final_contract reports\\contract_draft_report_<t>.xlsx

    1. read every sheet of the workbook the reviewer filled in
    2. CHECK FIRST: every row whose similarity score is below INSTRUCTIONS_REQUIRED_BELOW
       (0.80) must have Instructions. If one is missing, nothing else happens - no AI call, no
       document - and the rows to complete are listed.
    3. every row gets its text for the final contract:
         Instructions given            the AI rewrites the draft text as instructed
         no Instructions, score >= .80 the draft text is kept as it is - a table row stays a
                                       table row with its cells, a list stays a list; only
                                       text that came out of the PDF untidy (text read from
                                       an image, a table row without its cells) is rephrased
                                       by the AI without changing its content
       and every AI-written text is scored by a second AI call: how well it does what was
       asked, 0 to 1 (Confidence score). Text kept unchanged scores 1.00 without a call.
    4. written out:
         <draft>_final_contract_<t>.docx   the contract, in the draft's order and headings;
                                           the rows of a draft table form a real Word table
         the workbook                      Generated text + Confidence score filled in (the
                                           scorer's reason as a comment on the score)
         <draft>_contract_usage_<t>.csv    tokens of every AI call of this step

Settings (.env): INSTRUCTIONS_REQUIRED_BELOW=0.80, LLM_MODEL, its API key, LLM_MAX_TOKENS,
LLM_WORKERS.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

__all__ = ["ContractPart", "as_table", "check_instructions", "instructions_required_below",
           "main", "read_workbook", "row_text", "update_workbook", "write_contract",
           "write_word"]

HEADER_ROW = 4
COLUMNS = {"clause": "Clause", "draft": "Draft text", "passage": "Closest knowledge-base passage",
           "score": "Similarity score", "instructions": "Instructions",
           "generated": "Generated text", "confidence": "Confidence score", "id": "Id",
           "headings": "Headings", "part": "Part", "layout": "Layout",
           "passage_layout": "Passage layout"}
REQUIRED = ("clause", "draft", "score", "instructions", "generated", "confidence", "id")


def instructions_required_below(env_file: str | Path = ".env") -> float:
    """INSTRUCTIONS_REQUIRED_BELOW from .env (default 0.80)."""
    from dotenv import load_dotenv
    load_dotenv(env_file, override=False)
    raw = (os.environ.get("INSTRUCTIONS_REQUIRED_BELOW") or "0.80").strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"INSTRUCTIONS_REQUIRED_BELOW must be a number, got {raw!r}") from None
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"INSTRUCTIONS_REQUIRED_BELOW must be between 0 and 1, got {value}")
    return value


# ---------- 1. Reading the workbook ----------

@dataclass
class ContractPart:
    id: str                       # P1, P2, ... - the draft's order
    sheet: str
    row: int                      # Excel row number, to write the results back
    clause: str
    draft_text: str
    passage: str
    score: float | None
    instructions: str
    headings: list[str]
    part: str                     # text / table_row / list
    layout: dict | None = None    # table row: {"table", "header", "cells"}; None for text
    passage_layout: dict | None = None    # the same for the knowledge-base passage
    # results
    text: str | None = None
    cells: list[str] | None = None        # a table row's new cells
    confidence: float | None = None
    reason: str = ""
    how: str = ""                 # kept / tidied / instructed / failed / fixed
    notes: list[str] = field(default_factory=list)
    position: int | None = None   # place in the draft (from the draft store)

    @property
    def order(self) -> int:
        digits = re.sub(r"\D", "", self.id)
        return int(digits) if digits else 10**9

    @property
    def table(self) -> str | None:
        """The table this part is a row of (None for text)."""
        return self.layout.get("table") if self.layout and self.layout.get("cells") else None

    @property
    def header(self) -> list[str] | None:
        return self.layout.get("header") if self.layout else None


def _layout(value) -> dict | None:
    """The JSON of a Layout cell; None if empty or not a table row."""
    if not value:
        return None
    try:
        data = json.loads(str(value))
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        return None
    header = data.get("header")
    if header is not None and (not isinstance(header, list) or
                               len(header) != len(data["cells"])):
        return None                                   # broken by hand: read as text
    return {"table": str(data.get("table") or ""), "header": header,
            "cells": [str(c or "") for c in data["cells"]]}


def review_id_of(path: str | Path) -> str | None:
    """The review a workbook belongs to: stored in the workbook's properties by the review;
    for an older workbook taken from its name ('<draft>_report_<time>' -> '<draft>_<time>')."""
    from openpyxl import load_workbook
    try:
        wb = load_workbook(path, read_only=True)
        found = (wb.properties.identifier or "").strip()
        wb.close()
    except Exception:                                   # unreadable: read_workbook says why
        found = ""
    if found:
        return found
    m = re.match(r"^(.*)_report_(\d{8}-\d{6})", Path(path).stem)
    return f"{m.group(1)}_{m.group(2)}" if m else None


class TemplateError(RuntimeError):
    """The final contract cannot follow the draft's template. The message says why."""


def template_parts(parts: list[ContractPart], review_id: str, store) -> list[ContractPart]:
    """The draft's fixed template sections (1 and 6, from the draft store) merged with the
    workbook's parts, everything in the draft's order.

    The template check: every reviewed part of the draft must still be in the workbook - a
    deleted row would silently drop a clause from the contract."""
    _, stored = store.load_review(review_id)
    in_book = {p.id for p in parts}
    lost = [s for s in stored if not s.fixed and s.part_id not in in_book]
    if lost:
        listed = "; ".join(f"{s.part_id} {s.clause}" for s in lost[:10])
        raise TemplateError(f"{len(lost)} part(s) of the draft are missing from the workbook "
                            f"(rows deleted?): {listed}. Restore them, or run the review again")
    position = {s.part_id: s.position for s in stored}
    for p in parts:
        p.position = position.get(p.id)
    fixed = [ContractPart(id=s.part_id, sheet="", row=0, clause=s.clause, draft_text=s.text,
                          passage="", score=None, instructions="", headings=list(s.headings),
                          part=s.element_type,
                          layout=s.layout if s.layout and s.layout.get("cells") else None,
                          text=s.text, how="fixed", position=s.position,
                          reason="A fixed section of the template: copied as it is.")
             for s in stored if s.fixed]
    last = max(position.values(), default=0)
    return sorted([*parts, *fixed],
                  key=lambda p: (p.position if p.position is not None else last + p.order))


def read_workbook(path: str | Path) -> list[ContractPart]:
    """Every row of every sheet, in the draft's order."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    parts = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(min_row=HEADER_ROW, values_only=True))
        if not rows:
            continue
        header = [str(h).strip() if h is not None else "" for h in rows[0]]
        if COLUMNS["draft"] not in header:
            continue
        missing = [COLUMNS[k] for k in REQUIRED if COLUMNS[k] not in header]
        if missing:
            raise ValueError(f"sheet '{ws.title}' has no column {', '.join(missing)} - is this "
                             "a review workbook from this version?")
        at = {k: header.index(label) for k, label in COLUMNS.items() if label in header}
        for n, values in enumerate(rows[1:], start=HEADER_ROW + 1):
            values = list(values) + [None] * (len(header) - len(values))
            draft = values[at["draft"]]
            if not draft or not values[at["id"]]:
                continue
            score = values[at["score"]]
            heads = values[at["headings"]] if "headings" in at else ""
            parts.append(ContractPart(
                id=str(values[at["id"]]).strip(), sheet=ws.title, row=n,
                clause=str(values[at["clause"]] or ""), draft_text=str(draft),
                passage=str(values[at["passage"]] or "") if "passage" in at else "",
                score=float(score) if isinstance(score, (int, float)) else None,
                instructions=str(values[at["instructions"]] or "").strip(),
                headings=[h.strip() for h in str(heads or "").split(" > ") if h.strip()],
                part=str(values[at["part"]] or "text") if "part" in at else "text",
                layout=_layout(values[at["layout"]]) if "layout" in at else None,
                passage_layout=_layout(values[at["passage_layout"]])
                if "passage_layout" in at else None))
    wb.close()
    if not parts:
        raise ValueError(f"{Path(path).name}: no draft parts found - is this a review workbook?")
    return sorted(parts, key=lambda p: p.order)


# ---------- 2. The check that comes first ----------

def check_instructions(parts: list[ContractPart], limit: float) -> list[ContractPart]:
    """The rows that still need Instructions (similarity below limit, Instructions empty)."""
    return [p for p in parts if (p.score is None or p.score < limit) and not p.instructions]


# ---------- 3. Generating and scoring ----------

class ContractText(BaseModel):
    text: str = Field(description="The contract text for this part, and nothing else")


class TableRowText(BaseModel):
    cells: list[str] = Field(description="The new cells of this table row, one per column, "
                                         "in the order of the header")


class TextScore(BaseModel):
    score: float = Field(description="0 to 1: how well the new text does what was asked")
    reason: str = Field(description="One plain sentence explaining the score")

    @field_validator("score", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            return min(1.0, max(0.0, float(v)))
        except (TypeError, ValueError):
            return v


WRITE_SYSTEM = """\
You draft clauses of a commercial contract for a reviewer at Vestas. You get one part of the \
draft contract, the closest passage from Vestas' knowledge base (standards, signed contracts, \
technical documents) and the reviewer's instructions for this part.

Write the new text of this part for the final contract:
- Follow the instructions fully. Where they refer to the knowledge base, use the passage.
- Change only what the instructions require; keep everything else from the draft as it is, \
including numbers, deadlines, parties and defined terms.
- Do not add facts, numbers or obligations that are in neither the draft, the passage nor the \
instructions.
- Write in the draft's contract style. Return only the contract text - no comments, no \
headings, no clause number.
- Keep the draft's format: a list stays a list (one item per line, starting with "- "), \
paragraphs stay paragraphs (separated by an empty line). Content taken from the knowledge-base \
passage is fitted into this format.
- Keep the draft's numbering exactly: item numbers such as (a), (b), i., ii., 1., 2. stay as \
they are - never renumber, merge, add or drop numbered items unless the instructions say so. \
The contract follows a fixed template."""

WRITE_ROW_SYSTEM = """\
You draft a commercial contract for a reviewer at Vestas. The part you get is ONE ROW OF A \
TABLE in the draft contract: you get the table's column names, the row's cells, the closest \
passage from Vestas' knowledge base and the reviewer's instructions for this row.

Return the new cells of this row - exactly one cell per column, in the same order:
- Follow the instructions fully. Where they refer to the knowledge base, use the passage.
- Change only what the instructions require; keep every other cell exactly as it is.
- Do not add facts, numbers or obligations that are in neither the row, the passage nor the \
instructions.
- A cell holds what its column name says; keep cells as short as the draft's."""

TIDY_SYSTEM = """\
You prepare one part of a draft contract for the final contract. The text was extracted from a \
PDF and may be untidy: table cells joined with ';' or '|', column names in front of values, \
"Text in image:" in front of text read from a picture, broken words.

Rewrite it as clean, readable contract text:
- Keep every fact, number, deadline, party, condition and obligation exactly as it is.
- Do not add, remove or change any meaning. Do not summarise.
- Keep its format: a list stays a list (one item per line, starting with "- "), paragraphs \
stay paragraphs. A table row without its table becomes one clear sentence.
- Keep every number exactly: item numbers such as (a), (b), i., 1. are never changed.
Return only the text."""

SCORE_SYSTEM = """\
You check one part of a contract that an AI has written. You get the draft text, the closest \
knowledge-base passage, what the writer was asked to do, and the new text.

Score from 0 to 1 how well the new text does what was asked:
- 1.0: it does exactly what was asked, keeps everything else from the draft and adds nothing \
unsupported.
- around 0.7: mostly right, with a small gap (a detail missed, a small unasked change).
- 0.5 or less: it misses part of the request, changes something it should not, or adds facts \
that are in neither the draft, the passage nor the request.
Give one plain sentence as the reason."""

KEEP_REASON = "Draft text kept unchanged (no instructions; similarity {score:.2f})."


def needs_tidy(p: ContractPart) -> bool:
    """Text that came out of the PDF untidy - rephrased, not copied. A table row with its
    cells is not untidy: it is written back as a table row."""
    if p.table:
        return False
    t = p.draft_text
    return p.part == "table_row" or "|" in t or t.startswith("Text in image:")


def as_table(header: list[str] | None, cells: list[str]) -> str:
    """One row in its original format, for the AI: a small markdown table with its header."""
    def line(values):
        return "| " + " | ".join(" ".join(str(v).split()) for v in values) + " |"
    if not header:
        return line(cells)
    return "\n".join([line(header), "|" + "---|" * len(header), line(cells)])


def _passage(p: ContractPart) -> str:
    """The knowledge-base passage in the format it has in its own document."""
    if p.passage_layout:
        return ("(one row of a table in the knowledge base)\n"
                + as_table(p.passage_layout["header"], p.passage_layout["cells"]))
    return p.passage or "(none)"


def row_text(header: list[str] | None, cells: list[str]) -> str:
    """A table row as one line for the workbook: 'Schedule: 1; Document: ...'."""
    if not header:
        return ": ".join(c for c in cells if c)
    return "; ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)


def _ask_write(comparer, p: ContractPart):
    if p.instructions and p.table:
        content = (f"CLAUSE: {p.clause}\n\nTHE ROW IN THE DRAFT (column names first):\n"
                   f"{as_table(p.header, p.layout['cells'])}\n\nCLOSEST KNOWLEDGE-BASE "
                   f"PASSAGE:\n{_passage(p)}\n\nREVIEWER'S INSTRUCTIONS:\n{p.instructions}")
        return comparer.ask(WRITE_ROW_SYSTEM, content, TableRowText, purpose="write table row",
                            item=f"{p.id} {p.clause}")
    if p.instructions:
        content = (f"CLAUSE: {p.clause}\n\nDRAFT TEXT:\n{p.draft_text}\n\nCLOSEST KNOWLEDGE-BASE "
                   f"PASSAGE:\n{_passage(p)}\n\nREVIEWER'S INSTRUCTIONS:\n"
                   f"{p.instructions}")
        return comparer.ask(WRITE_SYSTEM, content, ContractText, purpose="write clause",
                            item=f"{p.id} {p.clause}")
    content = f"CLAUSE: {p.clause}\n\nEXTRACTED TEXT:\n{p.draft_text}"
    return comparer.ask(TIDY_SYSTEM, content, ContractText, purpose="tidy clause",
                        item=f"{p.id} {p.clause}")


def _ask_score(comparer, p: ContractPart):
    task = (f"Follow the reviewer's instructions: {p.instructions}" if p.instructions else
            "Rewrite the extracted text as clean contract text without changing its meaning.")
    if p.table and p.cells is not None:
        draft = as_table(p.header, p.layout["cells"])
        new = as_table(p.header, p.cells)
    else:
        draft, new = p.draft_text, p.text
    content = (f"DRAFT TEXT:\n{draft}\n\nCLOSEST KNOWLEDGE-BASE PASSAGE:\n"
               f"{_passage(p)}\n\nWHAT WAS ASKED:\n{task}\n\nNEW TEXT:\n{new}")
    return comparer.ask(SCORE_SYSTEM, content, TextScore, purpose="score clause",
                        item=f"{p.id} {p.clause}")


def _keep(p: ContractPart) -> ContractPart:
    if p.table:
        p.cells = list(p.layout["cells"])
        p.text = row_text(p.header, p.cells)
    else:
        p.text = p.draft_text.strip()
    p.confidence, p.how = 1.0, "kept"
    p.reason = KEEP_REASON.format(score=p.score or 0.0)
    return p


def _fail(p: ContractPart, problem: str) -> ContractPart:
    p.how, p.text, p.confidence, p.cells = "failed", None, None, None
    p.reason = f"Not written: {problem}. The draft text is used."
    return p


WRITE_ATTEMPTS = 2       # a failed write is tried once more (time-outs, rate limits, odd answers)


def _write_once(comparer, p: ContractPart) -> str | None:
    """One attempt: sets p.text (and p.cells); returns why it failed, or None."""
    answer, problem = _ask_write(comparer, p)
    if answer is None:
        return problem or "no answer"
    if isinstance(answer, TableRowText):
        cells = [" ".join(str(c).split()) for c in answer.cells]
        if len(cells) != len(p.layout["cells"]):
            return (f"the AI returned {len(cells)} cells for a row of "
                    f"{len(p.layout['cells'])} columns")
        p.cells, p.text = cells, row_text(p.header, cells)
        return None
    if not answer.text.strip():
        return "the answer was empty"
    p.text = answer.text.strip()
    return None


def _work(comparer, p: ContractPart, tidy=None, scorer=None) -> ContractPart:
    """comparer writes from instructions; tidy (LLM_TIDY_MODEL) tidies; scorer
    (LLM_SCORE_MODEL) scores - each falls back to comparer."""
    from contract_review.retrieval.compare import CUT_OFF
    if not p.instructions and not needs_tidy(p):
        return _keep(p)
    writer = comparer if p.instructions else (tidy or comparer)
    for attempt in range(1, WRITE_ATTEMPTS + 1):
        problem = _write_once(writer, p)
        if problem is None:
            break
        if problem.startswith(CUT_OFF):           # ask() already retried with low effort
            return _fail(p, f"{problem}, also with low reasoning effort")
    else:
        return _fail(p, f"{problem} (tried {attempt} times)")
    p.how = "instructed" if p.instructions else "tidied"
    score, problem = _ask_score(scorer or comparer, p)
    if score is None:
        p.confidence, p.reason = None, f"Not scored: {problem}."
    else:
        p.confidence, p.reason = round(score.score, 2), score.reason.strip()
    return p


def write_contract(parts: list[ContractPart], comparer, workers: int = 4, *, tidy=None,
                   scorer=None) -> list[ContractPart]:
    """Text and confidence for every part (several at a time). Parts kept from the draft need
    no AI call. tidy and scorer: smaller models for the simple tasks (None: comparer)."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda p: _work(comparer, p, tidy, scorer), parts))


# ---------- 4. Writing the results ----------

def _clean_heading(text: str) -> str:
    return " ".join(text.split())


def write_word(parts: list[ContractPart], path: str | Path, *, title: str,
               source: str = "") -> Path:
    """The final contract: the draft's headings and order, one paragraph per block of text."""
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    styles = doc.styles
    for name, size, bold in (("Normal", 11, False), ("Title", 20, True),
                             ("Heading 1", 14, True), ("Heading 2", 12, True),
                             ("Heading 3", 11, True), ("List Bullet", 11, False)):
        st = styles[name]
        st.font.name, st.font.size, st.font.bold = "Arial", Pt(size), bold
        st.font.color.rgb = RGBColor(0, 0, 0)
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        fonts = st.element.get_or_add_rPr().find(f"{w}rFonts")
        if fonts is not None:                             # Arial for every script; theme
            for attr in list(fonts.attrib):               # fonts would override it
                if attr.endswith("Theme") or attr.endswith("theme"):
                    del fonts.attrib[attr]
            for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
                fonts.set(f"{w}{attr}", "Arial")
        fmt = st.paragraph_format
        if name.startswith("Heading") or name == "Title":
            fmt.keep_with_next = True
            fmt.space_before, fmt.space_after = Pt(12), Pt(6)
        else:
            fmt.space_after = Pt(6)
    for section in doc.sections:
        section.left_margin = section.right_margin = Pt(72)
        section.top_margin = section.bottom_margin = Pt(72)

    doc.add_paragraph(title, style="Title")       # contract text only: no tool notes

    current: list[str] = []
    table, table_key = None, None
    for p in parts:
        heads = [_clean_heading(h) for h in p.headings]
        if not heads and p.clause:
            heads = [_clean_heading(p.clause.replace(" (one row of a table)", ""))]
        common = 0
        while common < min(len(heads), len(current)) and heads[common] == current[common]:
            common += 1
        for level, h in enumerate(heads[common:], start=common + 1):
            doc.add_heading(h, level=min(level, 3))
            table_key = None                              # a heading ends a table
        current = heads
        if p.table:                                       # a row of a draft table
            if table is None or table_key != p.table:
                if table_key is not None:                 # two tables in a row stay apart
                    doc.add_paragraph()
                table, table_key = _new_table(doc, p.header, len(p.layout["cells"])), p.table
            _add_row(table, p.cells if p.cells is not None else p.layout["cells"])
            continue
        table_key = None
        _add_text(doc, p.text if p.text else p.draft_text)
    for table in doc.tables:
        _fit_columns(table, doc.sections[0])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


_BULLET = re.compile(r"^\s*(?:[-•▪◦●*–]|\u2022)\s+")


def _add_text(doc, text: str) -> None:
    """Text in its own format: one paragraph per line (the parser and the AI keep line
    breaks), bullet lines as list items."""
    for line in (ln.strip() for ln in text.splitlines()):
        if not line:
            continue
        if _BULLET.match(line):
            doc.add_paragraph(_BULLET.sub("", line), style="List Bullet")
        else:
            doc.add_paragraph(line)


def _new_table(doc, header: list[str] | None, columns: int):
    """A Word table like the draft's: grid lines, the header row bold and shaded, repeated
    on every page."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    table = doc.add_table(rows=0, cols=columns)
    table.style = "Table Grid"
    if header:
        cells = table.add_row().cells
        for cell, name in zip(cells, header):
            run = cell.paragraphs[0].add_run(" ".join(str(name).split()))
            run.bold = True
            shading = OxmlElement("w:shd")
            shading.set(qn("w:val"), "clear")
            shading.set(qn("w:color"), "auto")
            shading.set(qn("w:fill"), "D9E2F3")
            cell._tc.get_or_add_tcPr().append(shading)
        repeat = OxmlElement("w:tblHeader")
        repeat.set(qn("w:val"), "true")
        table.rows[0]._tr.get_or_add_trPr().append(repeat)
    return table


def _fit_columns(table, section) -> None:
    """Column widths by content, like the draft's (a short 'Schedule' column, a wide
    'Purpose' column); every column gets at least 12% of the page width."""
    from docx.shared import Emu
    width = section.page_width - section.left_margin - section.right_margin
    longest = [max((len(r.cells[i].text) for r in table.rows), default=1) or 1
               for i in range(len(table.columns))]
    word = [max((len(w) for r in table.rows for w in r.cells[i].text.split()), default=1)
            for i in range(len(table.columns))]
    need = [max(min(50, n), 2.2 * w + 2) for n, w in zip(longest, word)]  # no word broken
    shares = [max(0.12, n / sum(need)) for n in need]
    shares = [x / sum(shares) for x in shares]
    table.autofit = False
    for i, share in enumerate(shares):
        w = Emu(int(width * share))
        table.columns[i].width = w
        for cell in table.columns[i].cells:
            cell.width = w


def _add_row(table, values: list[str]) -> None:
    cells = table.add_row().cells
    for cell, value in zip(cells, values):
        cell.text = " ".join(str(value or "").split())


def update_workbook(path: str | Path, parts: list[ContractPart]) -> Path:
    """Generated text and Confidence score into the reviewer's workbook. If Excel has the file
    open (Windows locks it), a copy is written next to it instead."""
    from openpyxl import load_workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font
    path = Path(path)
    wb = load_workbook(path)
    for p in parts:
        ws = wb[p.sheet]
        header = [c.value for c in ws[HEADER_ROW]]
        gcol = header.index(COLUMNS["generated"]) + 1
        ccol = header.index(COLUMNS["confidence"]) + 1
        text = p.text if p.text else ""
        if p.how == "failed":              # visible to the reviewer, never in the contract
            text = f"NOT WRITTEN - the draft text is in the contract. {p.reason}"
        g = ws.cell(row=p.row, column=gcol, value=text)
        c = ws.cell(row=p.row, column=ccol, value=p.confidence)
        for cell in (g, c):
            cell.font = Font(name="Arial", size=10)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        c.number_format = "0.00"
        c.comment = Comment(p.reason, "report agent") if p.reason else None
    try:
        wb.save(path)
        return path
    except PermissionError:
        copy = path.with_name(f"{path.stem}_with_generated_text.xlsx")
        wb.save(copy)
        return copy


# ---------- Command line ----------

def _stem(workbook: Path) -> str:
    """'contract_draft_report_20261209-091500' -> 'contract_draft'."""
    return re.sub(r"_report_\d{8}-\d{6}.*$", "", workbook.stem)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.retrieval.final_contract",
                                     description="Write the final contract from the review "
                                                 "workbook the reviewer filled in.")
    parser.add_argument("workbook", type=Path, help="the review workbook (.xlsx) with "
                                                    "Instructions filled in")
    parser.add_argument("--out-dir", type=Path, help="folder for the contract (default: the "
                                                     "workbook's folder)")
    parser.add_argument("--review-id", help="the review whose draft gives the fixed template "
                                            "sections (default: the one the workbook names)")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)
    if not args.workbook.is_file():
        parser.error(f"workbook not found: {args.workbook}")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    try:
        limit = instructions_required_below(args.env_file)
        parts = read_workbook(args.workbook)
    except (ValueError, OSError) as exc:
        print(f"Cannot read the workbook: {exc}", file=sys.stderr)
        return 1

    missing = check_instructions(parts, limit)           # before anything else happens
    if missing:
        print(f"Not started: {len(missing)} clause part(s) have a similarity score below "
              f"{limit:.2f} and no Instructions. Fill them in (red cells), save the "
              "workbook and run this again:", file=sys.stderr)
        for p in missing:
            score = "no match" if p.score is None else f"{p.score:.2f}"
            text = " ".join(p.draft_text.split())[:70]
            print(f"  - {p.sheet}, row {p.row}: {p.clause} ({score}): \"{text}…\"",
                  file=sys.stderr)
        return 1

    from contract_review.pipeline.draft_store import DraftStore, DraftStoreConfig, StoreError
    store_config = DraftStoreConfig.from_env(args.env_file)
    fixed_note = None
    if store_config.enabled:                    # sections 1 and 6 and the template check
        review_id = args.review_id or review_id_of(args.workbook)
        if not review_id:
            print("Not started: cannot tell which review the workbook belongs to - pass "
                  "--review-id (see python -m contract_review.agents.negotiation_agent "
                  "--list-reviews)", file=sys.stderr)
            return 1
        try:
            with DraftStore.reader(store_config) as store:
                merged = template_parts(parts, review_id, store)
        except (StoreError, TemplateError) as exc:
            print(f"Not started: {exc}", file=sys.stderr)
            return 1
    else:
        merged = parts
        fixed_note = ("DRAFT_STORE_ENABLED=false: the template's fixed sections (1 and 6) "
                      "are not in the final contract.")

    from contract_review.agents.report_agent import ReportAgent
    from contract_review.retrieval.compare import (
        ClauseComparer,
        CompareError,
        LLMConfig,
        write_usage_csv,
    )
    ai_needed = [p for p in parts if p.instructions or needs_tidy(p)]
    comparer = tidy = scorer = None
    if ai_needed:
        try:
            config = LLMConfig.from_env(args.env_file)
            comparer = ClauseComparer(config)                       # writes from instructions
            models = {config.model: comparer}
            for name in (config.tidy_model, config.score_model):     # one client per model
                if name and name not in models:
                    models[name] = ClauseComparer(config.for_task(name))
            tidy = models[config.tidy_model or config.model]
            scorer = models[config.score_model or config.model]
        except (CompareError, ValueError) as exc:
            print(f"AI not available: {exc}", file=sys.stderr)
            return 1
        print(f"The report agent writes {len(ai_needed)} of {len(parts)} part(s) - "
              f"instructions: {comparer.config.model}, tidying: {tidy.config.model}, "
              f"scoring: {scorer.config.model} (the rest are kept from the draft) ...")
    agent = ReportAgent(comparer, tidy_comparer=tidy, score_comparer=scorer)
    parts = agent.write_contract(parts)              # the workbook's parts only

    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = args.out_dir or args.workbook.parent
    stem = _stem(args.workbook)
    word = write_word(merged, out_dir / f"{stem}_final_contract_{stamp}.docx",
                      title="Final contract", source=f"{stem} (review workbook "
                                                    f"{args.workbook.name})")
    saved = update_workbook(args.workbook, parts)

    counts = {k: sum(p.how == k for p in parts)
              for k in ("kept", "tidied", "instructed", "failed")}
    scored = [p.confidence for p in parts if p.how in ("tidied", "instructed")
              and p.confidence is not None]
    print(f"Parts: {counts['instructed']} rewritten as instructed, {counts['tidied']} tidied, "
          f"{counts['kept']} kept unchanged, {counts['failed']} failed.")
    fixed = sum(p.how == "fixed" for p in merged)
    if fixed:
        print(f"Fixed template sections: {fixed} part(s) copied from the draft as they are.")
    if fixed_note:
        print(fixed_note, file=sys.stderr)
    failed = [p for p in parts if p.how == "failed"]
    if failed:
        print(f"\n{len(failed)} part(s) could not be written - the contract has their DRAFT "
              "text, so their instructions are NOT applied. Run this step again:",
              file=sys.stderr)
        for p in failed:
            print(f"  {p.sheet}, row {p.row}: {p.clause} - {p.reason}", file=sys.stderr)
    if scored:
        low = [p for p in parts if p.confidence is not None and p.confidence < 0.7]
        print(f"Confidence of AI-written parts: lowest {min(scored):.2f}, average "
              f"{sum(scored) / len(scored):.2f}; {len(low)} below 0.70 - check those first.")
    print(f"\nFinal contract:    {word.resolve()}")
    print(f"Workbook updated:  {saved.resolve()}")
    if comparer is not None:
        used = list({id(c): c for c in (comparer, tidy, scorer)}.values())
        usage = write_usage_csv([r for c in used for r in c.call_log],
                                out_dir / f"{stem}_contract_usage_{stamp}.csv")
        for c in used:
            cost = c.estimated_cost_usd
            print(f"AI usage:          {c.config.model}, {c.calls} call(s), "
                  f"{c.input_tokens:,} input / {c.output_tokens:,} output tokens"
                  + (f", about ${cost:.2f}" if cost is not None else ""))
        costs = [c.estimated_cost_usd for c in used]
        if len(used) > 1 and None not in costs:
            print(f"                   about ${sum(costs):.2f} in all")
        print(f"Usage per call:    {usage.resolve()}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
