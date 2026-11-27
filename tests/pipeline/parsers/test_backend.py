"""parsers/backend.py: the settings we pass to unstructured, and what comes back.

Office/web/e-mail formats and PDFs in 'fast' mode run without the layout model.
The hi_res test on the sample contract is slow and needs the model: opt in with RUN_HIRES=1.
"""
import os
from email.message import EmailMessage
from pathlib import Path

import pytest

# Import the backend BEFORE unstructured: it switches unstructured's telemetry off first.
from contract_review.pipeline.parsers import backend as ub
from contract_review.pipeline.parsers.backend import (
    PartitionConfig,
    PartitionError,
    partition_file,
)

pytest.importorskip("unstructured")

FAST = PartitionConfig(strategy="fast")


# ---------- Sample files ----------

@pytest.fixture(scope="module")
def samples(tmp_path_factory) -> Path:
    from datetime import date

    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    from pptx.util import Inches

    d = tmp_path_factory.mktemp("unstructured_samples")

    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "CONFIDENTIAL header"
    doc.add_heading("1 General", 1)
    doc.add_paragraph("This document lists spare-part commitments.")
    doc.add_heading("1.1 Spare parts", 2)
    t = doc.add_table(rows=4, cols=3)
    t.cell(0, 0).text = "Part"
    t.cell(0, 1).merge(t.cell(0, 2)).text = "Stock"
    t.cell(1, 1).text, t.cell(1, 2).text = "Min", "Max"
    t.cell(0, 0).merge(t.cell(1, 0))
    for r, row in enumerate([("Gearbox", "2", "4"), ("Blade bearing", "1", "3")], 2):
        for c, value in enumerate(row):
            t.cell(r, c).text = value
    doc.save(d / "spares.docx")

    wb = Workbook()
    ws = wb.active
    ws.title = "KPIs"
    ws.append(["KPI", "Target", "Since"])
    ws.append(["Availability", 0.97, date(2025, 1, 1)])
    ws.append([])
    ws.append(["Region", "Technicians"])
    ws.append(["North", 12])
    wb.save(d / "kpis.xlsx")

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Service performance"
    table = slide.shapes.add_table(2, 2, Inches(.5), Inches(2), Inches(6), Inches(1)).table
    for r, (a, b) in enumerate([("Region", "Availability"), ("North", "97.5%")]):
        table.cell(r, 0).text, table.cell(r, 1).text = a, b
    slide.notes_slide.notes_text_frame.text = "Mention the P1 response time."
    prs.save(d / "deck.pptx")

    msg = EmailMessage()
    msg["Subject"] = "Review comments on clause 4.2"
    msg["From"] = "legal@example.com"
    msg["To"] = "contracts@example.com"
    msg.set_content("plain")
    msg.add_alternative("<p>Clause 4.2 is too aggressive:</p><table><tr><th>Severity</th>"
                        "<th>Proposed</th></tr><tr><td>P1</td><td>2 hours</td></tr></table>",
                        subtype="html")
    msg.add_attachment(b"Part,Lead time\nGearbox,12 weeks\n", maintype="text", subtype="csv",
                       filename="lead_times.csv")
    (d / "comments.eml").write_bytes(bytes(msg))
    return d


def by_category(elements, category):
    return [e for e in elements if e.category == category]


# ---------- Settings passed to unstructured ----------

@pytest.fixture
def captured(monkeypatch, contract_draft_pdf):
    """Replace unstructured's partition() to see exactly which settings we pass."""
    from unstructured.partition import auto
    calls = []
    monkeypatch.setattr(auto, "partition", lambda **kw: calls.append(kw) or [])
    monkeypatch.setattr(ub, "hi_res_available", lambda: True)
    return calls, contract_draft_pdf


def test_pdf_tables_are_not_skipped(captured):
    calls, pdf = captured
    partition_file(pdf)
    kw = calls[0]
    assert kw["skip_infer_table_types"] == []          # unstructured skips PDFs by default
    assert kw["strategy"] == "hi_res" and kw["languages"] == ["eng"]


def test_drafts_write_no_images(captured):
    calls, pdf = captured
    partition_file(pdf)                                 # no image_dir = draft
    assert "extract_image_block_output_dir" not in calls[0]


def test_knowledge_base_saves_picture_and_table_crops(captured, tmp_path):
    calls, pdf = captured
    partition_file(pdf, image_dir=tmp_path / "assets")
    assert calls[0]["extract_image_block_types"] == ["Image", "Table"]
    assert calls[0]["extract_image_block_output_dir"] == str(tmp_path / "assets")


def test_telemetry_is_switched_off():
    assert os.environ["DO_NOT_TRACK"] and os.environ["SCARF_NO_ANALYTICS"]


# ---------- hi_res must never silently become fast ----------

def test_missing_layout_model_fails_loudly(monkeypatch, contract_draft_pdf):
    monkeypatch.setattr(ub, "hi_res_available", lambda: False)
    with pytest.raises(PartitionError, match="Python 3.12"):
        partition_file(contract_draft_pdf)


def test_office_files_do_not_need_the_layout_model(monkeypatch, samples):
    monkeypatch.setattr(ub, "hi_res_available", lambda: False)
    assert partition_file(samples / "spares.docx")      # works without the model


# ---------- What comes back, per format ----------

def test_docx(samples):
    els = partition_file(samples / "spares.docx")
    assert [e.text for e in by_category(els, "Header")] == ["CONFIDENTIAL header"]
    titles = by_category(els, "Title")
    assert [(t.text, t.depth) for t in titles] == [("1 General", 0), ("1.1 Spare parts", 1)]
    (table,) = by_category(els, "Table")
    assert 'rowspan="2"' in table.table_html and 'colspan="2"' in table.table_html


def test_xlsx_sheets_and_subtables(samples):
    tables = by_category(partition_file(samples / "kpis.xlsx"), "Table")
    assert len(tables) == 2                             # split on the empty row
    assert {t.sheet for t in tables} == {"KPIs"}
    assert "<td>Availability</td>" in tables[0].table_html


def test_pptx_includes_speaker_notes(samples):
    els = partition_file(samples / "deck.pptx")
    assert any(e.text == "Mention the P1 response time." for e in els)
    assert by_category(els, "Table")[0].page == 1


def test_email_body_and_attachment(samples):
    els = partition_file(samples / "comments.eml")
    body, attachment = by_category(els, "Table")
    assert body.subject == "Review comments on clause 4.2"
    assert body.sender == ["legal@example.com"]
    assert attachment.source_file == "lead_times.csv"
    assert attachment.attached_to == "comments.eml"


def test_pdf_fast_gives_pages_and_positions(contract_draft_pdf):
    els = partition_file(contract_draft_pdf, FAST)
    assert {e.page for e in els} == set(range(1, 11))
    assert by_category(els, "Footer") and by_category(els, "Header")
    title = next(e for e in els if e.text.startswith("3.2 Quality Management"))
    x0, top, x1, bottom = title.bbox
    assert 0 <= x0 < x1 and 0 <= top < bottom <= title.page_height


# ---------- Errors ----------

def test_missing_file(tmp_path):
    with pytest.raises(PartitionError, match="not found"):
        partition_file(tmp_path / "nope.pdf")


def test_damaged_binary_file_is_refused_not_read_as_text(tmp_path):
    # unstructured would read this as plain text and return "not a word file" as content.
    bad = tmp_path / "broken.docx"
    bad.write_bytes(b"not a word file")
    with pytest.raises(PartitionError, match="broken.docx: the content is TXT, not DOCX"):
        partition_file(bad)


def test_text_formats_are_not_checked(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("Plain notes without any markdown syntax.")
    assert partition_file(notes)


@pytest.mark.parametrize(("error", "hint"), [
    (OSError("ProxyError: huggingface.co 403"), "layout model could not be downloaded"),
    (OSError("TesseractNotFoundError: tesseract is not installed"), "Tesseract"),
    (OSError("PDFInfoNotInstalledError: Unable to get page count. Is poppler installed?"),
     "Poppler"),
])
def test_error_hints(error, hint):
    assert hint in ub._explain(error, Path("contract.pdf"))


# ---------- hi_res on the sample contract (slow, opt-in) ----------

@pytest.mark.skipif(not os.environ.get("RUN_HIRES"), reason="slow: set RUN_HIRES=1 to run")
def test_hi_res_returns_contract_tables_as_grids(contract_draft_pdf):
    tables = by_category(partition_file(contract_draft_pdf), "Table")
    assert len(tables) >= 4
    assert all(t.table_html and "<table>" in t.table_html for t in tables)
