"""final_contract.py - the report agent writes the final contract from the reviewer's workbook.

    python -m contract_review.retrieval.final_contract reports\\contract_draft_report_<t>.xlsx

    1. read every sheet of the workbook the reviewer filled in
    2. CHECK FIRST: every row whose similarity score is below INSTRUCTIONS_REQUIRED_BELOW
       (0.80) must have Instructions. If one is missing, nothing else happens - no AI call, no
       document - and the rows to complete are listed.
    3. every row gets its text for the final contract:
         Instructions given            the AI rewrites the draft text as instructed
         no Instructions, score >= .80 the draft text is kept; parts that came out of the PDF
                                       untidy (table rows, text read from an image) are
                                       rephrased by the AI into clean contract text without
                                       changing their content
       and every AI-written text is scored by a second AI call: how well it does what was
       asked, 0 to 1 (Confidence score). Text kept unchanged scores 1.00 without a call.
    4. written out:
         <draft>_final_contract_<t>.docx   the contract, in the draft's order and headings
         the workbook                      Generated text + Confidence score filled in (the
                                           scorer's reason as a comment on the score)
         <draft>_contract_usage_<t>.csv    tokens of every AI call of this step

Settings (.env): INSTRUCTIONS_REQUIRED_BELOW=0.80, LLM_MODEL, its API key, LLM_MAX_TOKENS,
LLM_WORKERS.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

__all__ = ["ContractPart", "check_instructions", "instructions_required_below", "main",
           "read_workbook", "update_workbook", "write_contract", "write_word"]

HEADER_ROW = 4
COLUMNS = {"clause": "Clause", "draft": "Draft text", "passage": "Closest knowledge-base passage",
           "score": "Similarity score", "instructions": "Instructions",
           "generated": "Generated text", "confidence": "Confidence score", "id": "Id",
           "headings": "Headings", "part": "Part"}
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
    # results
    text: str | None = None
    confidence: float | None = None
    reason: str = ""
    how: str = ""                 # kept / tidied / instructed / failed
    notes: list[str] = field(default_factory=list)

    @property
    def order(self) -> int:
        digits = re.sub(r"\D", "", self.id)
        return int(digits) if digits else 10**9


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
                part=str(values[at["part"]] or "text") if "part" in at else "text"))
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
headings, no clause number."""

TIDY_SYSTEM = """\
You prepare one part of a draft contract for the final contract. The text was extracted from a \
PDF and may be untidy: table cells joined with ';' or '|', column names in front of values, \
"Text in image:" in front of text read from a picture, broken words.

Rewrite it as clean, readable contract text:
- Keep every fact, number, deadline, party, condition and obligation exactly as it is.
- Do not add, remove or change any meaning. Do not summarise.
- A table row becomes one clear sentence or a short list item.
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
    """Text that came out of the PDF untidy - rephrased, not copied."""
    t = p.draft_text
    return p.part == "table_row" or "|" in t or t.startswith("Text in image:")


def _ask_write(comparer, p: ContractPart):
    if p.instructions:
        content = (f"CLAUSE: {p.clause}\n\nDRAFT TEXT:\n{p.draft_text}\n\nCLOSEST KNOWLEDGE-BASE "
                   f"PASSAGE:\n{p.passage or '(none)'}\n\nREVIEWER'S INSTRUCTIONS:\n"
                   f"{p.instructions}")
        return comparer.ask(WRITE_SYSTEM, content, ContractText, purpose="write clause",
                            item=f"{p.id} {p.clause}")
    content = f"CLAUSE: {p.clause}\n\nEXTRACTED TEXT:\n{p.draft_text}"
    return comparer.ask(TIDY_SYSTEM, content, ContractText, purpose="tidy clause",
                        item=f"{p.id} {p.clause}")


def _ask_score(comparer, p: ContractPart):
    task = (f"Follow the reviewer's instructions: {p.instructions}" if p.instructions else
            "Rewrite the extracted text as clean contract text without changing its meaning.")
    content = (f"DRAFT TEXT:\n{p.draft_text}\n\nCLOSEST KNOWLEDGE-BASE PASSAGE:\n"
               f"{p.passage or '(none)'}\n\nWHAT WAS ASKED:\n{task}\n\nNEW TEXT:\n{p.text}")
    return comparer.ask(SCORE_SYSTEM, content, TextScore, purpose="score clause",
                        item=f"{p.id} {p.clause}")


def _work(comparer, p: ContractPart) -> ContractPart:
    if not p.instructions and not needs_tidy(p):
        p.text, p.confidence, p.how = " ".join(p.draft_text.split()), 1.0, "kept"
        p.reason = KEEP_REASON.format(score=p.score or 0.0)
        return p
    answer, problem = _ask_write(comparer, p)
    if answer is None or not answer.text.strip():
        p.how, p.text, p.confidence = "failed", None, None
        p.reason = f"Not written: {problem or 'the answer was empty'}. The draft text is used."
        return p
    p.text = answer.text.strip()
    p.how = "instructed" if p.instructions else "tidied"
    score, problem = _ask_score(comparer, p)
    if score is None:
        p.confidence, p.reason = None, f"Not scored: {problem}."
    else:
        p.confidence, p.reason = round(score.score, 2), score.reason.strip()
    return p


def write_contract(parts: list[ContractPart], comparer, workers: int = 4) -> list[ContractPart]:
    """Text and confidence for every part (several at a time). Parts kept from the draft need
    no AI call."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(lambda p: _work(comparer, p), parts))


# ---------- 4. Writing the results ----------

def _clean_heading(text: str) -> str:
    return " ".join(text.split())


def write_word(parts: list[ContractPart], path: str | Path, *, title: str,
               source: str) -> Path:
    """The final contract: the draft's headings and order, one paragraph per block of text."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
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

    doc.add_paragraph(title, style="Title")
    sub = doc.add_paragraph(f"Prepared from {source} on {datetime.now():%Y-%m-%d}.")
    sub.alignment = WD_ALIGN_PARAGRAPH.LEFT
    sub.runs[0].italic = True

    current: list[str] = []
    for p in parts:
        heads = [_clean_heading(h) for h in p.headings]
        if not heads and p.clause:
            heads = [_clean_heading(p.clause.replace(" (one row of a table)", ""))]
        common = 0
        while common < min(len(heads), len(current)) and heads[common] == current[common]:
            common += 1
        for level, h in enumerate(heads[common:], start=common + 1):
            doc.add_heading(h, level=min(level, 3))
        current = heads
        text = p.text if p.text else p.draft_text
        style = "List Bullet" if p.part == "table_row" else None
        blocks = [b.strip() for b in re.split(r"\n\s*\n|\n(?=[-•]\s)", text) if b.strip()]
        for block in blocks:
            line = re.sub(r"^[-•]\s+", "", " ".join(block.split()))
            para = doc.add_paragraph(line, style=style or ("List Bullet" if block[:2] in
                                                           ("- ", "• ") else None))
            if p.how == "failed":
                note = para.add_run(" [AI rewrite failed - draft text used; see the workbook]")
                note.italic = True
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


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
        g = ws.cell(row=p.row, column=gcol, value=p.text if p.text else "")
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

    from contract_review.agents.report_agent import ReportAgent
    from contract_review.retrieval.compare import (
        ClauseComparer,
        CompareError,
        LLMConfig,
        write_usage_csv,
    )
    ai_needed = [p for p in parts if p.instructions or needs_tidy(p)]
    comparer = None
    if ai_needed:
        try:
            comparer = ClauseComparer(LLMConfig.from_env(args.env_file))
        except (CompareError, ValueError) as exc:
            print(f"AI not available: {exc}", file=sys.stderr)
            return 1
        print(f"The report agent writes {len(ai_needed)} of {len(parts)} part(s) with "
              f"{comparer.config.model} (the rest are kept from the draft) ...")
    agent = ReportAgent(comparer)
    parts = agent.write_contract(parts)

    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = args.out_dir or args.workbook.parent
    stem = _stem(args.workbook)
    word = write_word(parts, out_dir / f"{stem}_final_contract_{stamp}.docx",
                      title="Final contract", source=f"{stem} (review workbook "
                                                    f"{args.workbook.name})")
    saved = update_workbook(args.workbook, parts)

    counts = {k: sum(p.how == k for p in parts)
              for k in ("kept", "tidied", "instructed", "failed")}
    scored = [p.confidence for p in parts if p.how in ("tidied", "instructed")
              and p.confidence is not None]
    print(f"Parts: {counts['instructed']} rewritten as instructed, {counts['tidied']} tidied, "
          f"{counts['kept']} kept unchanged, {counts['failed']} failed.")
    if scored:
        low = [p for p in parts if p.confidence is not None and p.confidence < 0.7]
        print(f"Confidence of AI-written parts: lowest {min(scored):.2f}, average "
              f"{sum(scored) / len(scored):.2f}; {len(low)} below 0.70 - check those first.")
    print(f"\nFinal contract:    {word.resolve()}")
    print(f"Workbook updated:  {saved.resolve()}")
    if comparer is not None:
        usage = write_usage_csv(comparer.call_log,
                                out_dir / f"{stem}_contract_usage_{stamp}.csv")
        cost = comparer.estimated_cost_usd
        print(f"AI usage:          {comparer.config.model}, {comparer.calls} call(s), "
              f"{comparer.input_tokens:,} input / {comparer.output_tokens:,} output tokens"
              + (f", about ${cost:.2f}" if cost is not None else ""))
        print(f"Usage per call:    {usage.resolve()}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
