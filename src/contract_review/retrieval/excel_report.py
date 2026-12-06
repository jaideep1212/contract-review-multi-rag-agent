"""excel_report.py - the review as an Excel workbook the reviewer fills in.

Five worksheets, one row per part of the draft (paragraph, list, table row):

  Legal, Manufacturing, Service, Sustainability
      the draft parts filed under that team whose closest knowledge-base passage of that team
      reaches the close-match limit (REVIEW_CLOSE_SCORE, 0.70): the passage, its source and
      the similarity score
  No close match
      every other part: General parts (no team was certain) and parts whose best passage is
      below the limit - with the two best scores from two different teams

Columns the reviewer fills in (yellow; lists offer the choices):
  Final contract should use   Knowledge base / Draft contract
  Section in final contract   (No close match sheet only) Legal / Manufacturing / ...
  Reviewer notes              free text
With --llm the AI's verdict and explanation are added for every part.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from contract_review.common.models import Section
from contract_review.pipeline.classify import TEAM_SECTIONS

__all__ = ["NO_MATCH_SHEET", "USE_CHOICES", "placement", "write_workbook"]

NO_MATCH_SHEET = "No close match"
USE_CHOICES = ("Knowledge base", "Draft contract")
TEXT_LIMIT = 2000                    # characters per text cell (Excel allows 32,767)
FIRST_ROW = 5                        # rows 1-3: title and legend, row 4: column headers

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F3864")
INPUT_HEADER_FILL = PatternFill("solid", start_color="FFD966")
INPUT_FILL = PatternFill("solid", start_color="FFF2CC")
SCORE_FILLS = {"very_close": "C6EFCE", "close": "E2EFDA", "partial": "FFEB9C", "none": "F8CBAD"}
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
AI_LABELS = {"consistent": "Consistent", "deviates": "Deviates", "not_covered": "Not covered",
             "needs_manual_review": "Could not be checked", "unavailable": "Not available"}


def placement(review, limit: float) -> dict[str, tuple]:
    """chunk id -> (team section or None for "No close match", [(team, best hit)] best first).
    The workbook and the report agent's last AI call use the same placement."""
    out = {}
    for m in review.matches:
        cid, s = m.draft.metadata.chunk_id, m.draft.metadata.section
        best = sorted((getattr(review, "section_best", {}) or {}).get(cid, {}).items(),
                      key=lambda kv: -kv[1].score)
        if not best and m.hits:                 # no per-team scores kept: use the hits
            seen = {}
            for h in m.hits:
                sec = h.chunk.metadata.section
                if sec in TEAM_SECTIONS and sec not in seen:
                    seen[sec] = h
            best = list(seen.items())
        ok = s in TEAM_SECTIONS and m.best_score is not None and m.best_score >= limit
        out[cid] = (s if ok else None, best)
    return out


def write_workbook(review, path: str | Path, *, bands, team_names: dict,
                   clause_name: Callable, where: Callable, assessments: dict | None = None,
                   general_below: float = 0.60, advice: dict | None = None) -> Path:
    """Write the five worksheets; returns the file path.
    advice: chunk id -> the AI's suggestion (report agent, --llm) for the AI columns."""
    path = Path(path)
    limit = bands.close
    confidence = {cid: d for d in getattr(review, "sections", []) for cid in d.chunk_ids}
    where_to = placement(review, limit)
    placed: dict[Section, list] = {s: [] for s in TEAM_SECTIONS}
    unplaced = []
    for m in review.matches:
        sheet = where_to[m.draft.metadata.chunk_id][0]
        (placed[sheet] if sheet is not None else unplaced).append(m)

    wb = Workbook()
    wb.remove(wb.active)
    ai = assessments is not None
    for s in TEAM_SECTIONS:
        ws = wb.create_sheet(team_names[s].split(" (")[0])
        cols = [("Clause", 28), ("Part", 10), ("Draft text", 60),
                ("Closest knowledge-base passage", 60), ("Source", 32),
                ("Similarity score", 11), ("Match", 16)]
        cols += [("AI verdict", 14), ("AI explanation", 50)] if ai else []
        cols += [("AI suggests: use", 15), ("AI reason", 40)] if advice is not None else []
        cols += [("Final contract should use", 18, "input"), ("Reviewer notes", 45, "input")]
        _start(ws, f"{team_names[s]} - draft parts and their closest {team_names[s]} passage",
               cols, limit, sheet5=False)
        rows = []
        for m in placed[s]:
            hit = m.hits[0]
            row = [clause_name(m), _part(m), _clip(m.draft.text), _clip(hit.chunk.text),
                   where(hit), round(hit.score, 2), bands.band(hit.score).match]
            row += _ai(assessments, m) if ai else []
            row += _advice(advice, m, team_names, section=False) if advice is not None else []
            rows.append(row + ["", ""])
        _fill(ws, rows, cols, score_cols=[6], bands=bands, choices={
            len(cols) - 1: USE_CHOICES})

    ws = wb.create_sheet(NO_MATCH_SHEET)
    cols = [("Clause", 28), ("Part", 10), ("Draft text", 60), ("Filed under", 22),
            ("Why it is here", 34),
            ("Best section", 15), ("Best score", 10), ("Best passage", 50), ("Best source", 30),
            ("2nd section", 15), ("2nd score", 10), ("2nd passage", 50), ("2nd source", 30)]
    cols += [("AI verdict", 14), ("AI explanation", 50)] if ai else []
    cols += ([("AI suggests: section", 15), ("AI suggests: use", 15), ("AI reason", 40)]
             if advice is not None else [])
    cols += [("Section in final contract", 18, "input"),
             ("Final contract should use", 18, "input"), ("Reviewer notes", 45, "input")]
    _start(ws, f"Draft parts with no close match (best similarity below {limit:.2f}) or no "
               "certain team", cols, limit, sheet5=True)
    rows = []
    for m in unplaced:
        cid = m.draft.metadata.chunk_id
        best = where_to[cid][1]
        d = confidence.get(cid)
        filed = team_names[m.draft.metadata.section].split(" (")[0]
        if d is not None:
            filed += f" (confidence {d.confidence:.2f})"
        row = [clause_name(m), _part(m), _clip(m.draft.text), filed,
               _why(m, d, limit, general_below)]
        for i in range(2):
            if i < len(best):
                sec, hit = best[i]
                row += [team_names[sec], round(hit.score, 2), _clip(hit.chunk.text), where(hit)]
            else:
                row += ["-", None, "No passage of another team among the closest ones", ""]
        row += _ai(assessments, m) if ai else []
        row += _advice(advice, m, team_names, section=True) if advice is not None else []
        rows.append(row + ["", "", ""])
    _fill(ws, rows, cols, score_cols=[7, 11], bands=bands, choices={
        len(cols) - 2: tuple(team_names[s].split(" (")[0] for s in TEAM_SECTIONS),
        len(cols) - 1: USE_CHOICES})

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


# ---------- helpers ----------

def _part(m) -> str:
    return "Table row" if m.draft.metadata.element_type.value == "table_row" else "Text"


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT - 1] + "…"


def _why(m, d, limit: float, general_below: float) -> str:
    if m.draft.metadata.section == Section.GENERAL:
        reason = d.reason if d is not None else "no team was certain"
        return f"No team reached {general_below:.2f} confidence: {reason}."
    score = m.best_score
    if score is None:
        return "Nothing similar in its team's documents."
    return f"Its best passage in its own team scores {score:.2f}, below {limit:.2f}."


def _ai(assessments: dict | None, m) -> list:
    a = (assessments or {}).get(m.draft.metadata.chunk_id)
    if a is None:
        return ["", ""]
    text = a.summary
    for diff in a.differences:
        text += (f"\n- {diff.topic}: the draft says \"{diff.draft_says}\"; the knowledge base "
                 f"says \"{diff.knowledge_base_says}\"")
    return [AI_LABELS.get(a.status, a.status), _clip(text) if len(text) > TEXT_LIMIT else text]


def _advice(advice: dict, m, team_names: dict, *, section: bool) -> list:
    a = advice.get(m.draft.metadata.chunk_id)
    use = {"knowledge_base": "Knowledge base", "draft_contract": "Draft contract"}
    if a is None:
        return (["-"] if section else []) + ["-", "No AI suggestion for this part."]
    name = team_names[Section(a.section)].split(" (")[0]
    return ([name] if section else []) + [use[a.use], a.reason]


def _start(ws, title: str, cols: list, limit: float, *, sheet5: bool) -> None:
    ws["A1"] = title
    ws["A1"].font = Font(name=FONT, bold=True, size=13)
    choose = ("Pick the section and the version for the final contract from the lists"
              if sheet5 else "Pick the version for the final contract from the list")
    ws["A2"] = (f"Yellow columns are for the reviewer: {choose} and add your own points in "
                "Reviewer notes. Every other column comes from the review.")
    ws["A3"] = (f"Similarity score: how close the passage is in meaning (1.00 = the same "
                f"text). {limit:.2f} or more is a close match. A high score does not mean "
                "the numbers, deadlines and limits are the same - compare them.")
    for cell in ("A2", "A3"):
        ws[cell].font = Font(name=FONT, size=10, italic=True)
    header_row = FIRST_ROW - 1
    for i, col in enumerate(cols, start=1):
        name, width = col[0], col[1]
        c = ws.cell(row=header_row, column=i, value=name)
        is_input = len(col) > 2
        c.font = Font(name=FONT, bold=True, color="000000" if is_input else "FFFFFF")
        c.fill = INPUT_HEADER_FILL if is_input else HEADER_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = BORDER
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.row_dimensions[header_row].height = 32
    ws.freeze_panes = ws.cell(row=FIRST_ROW, column=2)
    ws.page_setup.orientation = "landscape"              # printing: all columns on one page
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = f"{header_row}:{header_row}"


def _fill(ws, rows: list[list], cols: list, *, score_cols: list[int], bands,
          choices: dict[int, tuple]) -> None:
    last_col = get_column_letter(len(cols))
    if not rows:
        ws.cell(row=FIRST_ROW, column=1, value="No draft parts on this sheet.").font = Font(
            name=FONT, italic=True)
        return
    inputs = {i for i, col in enumerate(cols, start=1) if len(col) > 2}
    for r, row in enumerate(rows, start=FIRST_ROW):
        for i, value in enumerate(row, start=1):
            c = ws.cell(row=r, column=i, value=value)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BORDER
            if i in inputs:
                c.fill = INPUT_FILL
            if i in score_cols and isinstance(value, (int, float)):
                c.number_format = "0.00"
                c.fill = PatternFill("solid", start_color=SCORE_FILLS[bands.band(value).key])
    end = FIRST_ROW + len(rows) - 1
    for col, options in choices.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"',
                            allow_blank=True, showErrorMessage=True,
                            errorTitle="Choose from the list",
                            error="Please pick one of: " + ", ".join(options))
        letter = get_column_letter(col)
        dv.add(f"{letter}{FIRST_ROW}:{letter}{end}")
        ws.add_data_validation(dv)
    ws.auto_filter.ref = f"A{FIRST_ROW - 1}:{last_col}{end}"
