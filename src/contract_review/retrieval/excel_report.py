"""excel_report.py - turn a report document (report_document.py) into an Excel workbook.

It reads only the JSON document: one worksheet per sheet, the columns as the document lists
them, one row per draft part. Nothing here knows about the review itself, so any document
with the same layout - also one a reviewer has edited on a web page - converts the same way.

  types of columns    text, number, score (coloured by its band), label (a choice value
                      shown with its label), input_choice (yellow, a dropdown of the
                      document's choices), input_text (yellow, free text)
"""
from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

__all__ = ["write_workbook"]

TEXT_LIMIT = 2000                    # characters per text cell (Excel allows 32,767)
FIRST_ROW = 5                        # rows 1-3: title and legend, row 4: column headers
FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F3864")
INPUT_HEADER_FILL = PatternFill("solid", start_color="FFD966")
INPUT_FILL = PatternFill("solid", start_color="FFF2CC")
SCORE_FILLS = {"very_close": "C6EFCE", "close": "E2EFDA", "partial": "FFEB9C", "none": "F8CBAD"}
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def write_workbook(doc: dict, path: str | Path) -> Path:
    """Write the report document as an .xlsx file; returns the path."""
    path = Path(path)
    labels = {name: {c["value"]: c["label"] for c in options}
              for name, options in doc.get("choices", {}).items()}
    limit = doc.get("settings", {}).get("close_match_limit", 0.70)
    wb = Workbook()
    wb.remove(wb.active)
    for sheet in doc["sheets"]:
        ws = wb.create_sheet(sheet["name"][:31])
        cols = sheet["columns"]
        _start(ws, sheet["title"], cols, limit,
               has_section=any(c["key"] == "reviewer.section" for c in cols))
        _fill(ws, sheet["rows"], cols, labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


# ---------- helpers ----------

def value_at(row: dict, key: str):
    """'matches.0.source.label' -> row["matches"][0]["source"]["label"]; None if missing."""
    value = row
    for part in key.split("."):
        if isinstance(value, list):
            i = int(part)
            value = value[i] if i < len(value) else None
        elif isinstance(value, dict):
            value = value.get(part)
        else:
            return None
        if value is None:
            return None
    return value


def _band_at(row: dict, key: str) -> str | None:
    """The band stored next to a score: 'matches.0.score' -> 'matches.0.band'."""
    return value_at(row, key.rsplit(".", 1)[0] + ".band") if "." in key else None


def _clip(text: str) -> str:
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT - 1] + "…"


def _start(ws, title: str, cols: list[dict], limit: float, *, has_section: bool) -> None:
    ws["A1"] = title
    ws["A1"].font = Font(name=FONT, bold=True, size=13)
    choose = ("Pick the section and the version for the final contract from the lists"
              if has_section else "Pick the version for the final contract from the list")
    ws["A2"] = (f"Yellow columns are for the reviewer: {choose} and add your own points in "
                "Reviewer notes. Every other column comes from the review.")
    ws["A3"] = (f"Similarity score: how close the passage is in meaning (1.00 = the same "
                f"text). {limit:.2f} or more is a close match. A high score does not mean "
                "the numbers, deadlines and limits are the same - compare them.")
    for cell in ("A2", "A3"):
        ws[cell].font = Font(name=FONT, size=10, italic=True)
    header_row = FIRST_ROW - 1
    for i, col in enumerate(cols, start=1):
        is_input = col["type"].startswith("input")
        c = ws.cell(row=header_row, column=i, value=col["label"])
        c.font = Font(name=FONT, bold=True, color="000000" if is_input else "FFFFFF")
        c.fill = INPUT_HEADER_FILL if is_input else HEADER_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = BORDER
        ws.column_dimensions[get_column_letter(i)].width = col.get("width", 15)
    ws.row_dimensions[header_row].height = 32
    ws.freeze_panes = ws.cell(row=FIRST_ROW, column=2)
    ws.page_setup.orientation = "landscape"              # printing: all columns on one page
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = f"{header_row}:{header_row}"


def _cell_value(row: dict, col: dict, labels: dict):
    value = value_at(row, col["key"])
    kind = col["type"]
    if kind in ("label", "input_choice") and value is not None:
        return labels.get(col.get("choices"), {}).get(value, value)
    if kind in ("score", "number") and isinstance(value, (int, float)):
        return round(value, 2)
    if kind == "label" and value is None:
        return "-"
    if isinstance(value, str):
        return _clip(value)
    return value


def _fill(ws, rows: list[dict], cols: list[dict], labels: dict) -> None:
    if not rows:
        ws.cell(row=FIRST_ROW, column=1, value="No draft parts on this sheet.").font = Font(
            name=FONT, italic=True)
        return
    for r, row in enumerate(rows, start=FIRST_ROW):
        for i, col in enumerate(cols, start=1):
            c = ws.cell(row=r, column=i, value=_cell_value(row, col, labels))
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BORDER
            if col["type"].startswith("input"):
                c.fill = INPUT_FILL
            if col["type"] in ("score", "number") and isinstance(c.value, (int, float)):
                c.number_format = "0.00"
            band = _band_at(row, col["key"]) if col["type"] == "score" else None
            if band in SCORE_FILLS:
                c.fill = PatternFill("solid", start_color=SCORE_FILLS[band])
    end = FIRST_ROW + len(rows) - 1
    for i, col in enumerate(cols, start=1):
        if col["type"] != "input_choice":
            continue
        options = list(labels.get(col["choices"], {}).values())
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"',
                            allow_blank=True, showErrorMessage=True,
                            errorTitle="Choose from the list",
                            error="Please pick one of: " + ", ".join(options))
        letter = get_column_letter(i)
        dv.add(f"{letter}{FIRST_ROW}:{letter}{end}")
        ws.add_data_validation(dv)
    ws.auto_filter.ref = f"A{FIRST_ROW - 1}:{get_column_letter(len(cols))}{end}"
