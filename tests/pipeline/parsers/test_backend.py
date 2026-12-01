"""parsers/backend.py: the settings we pass to unstructured, and what comes back.

Office/web/e-mail formats and PDFs in 'fast' mode run without the layout model.
The hi_res test on the sample contract is slow and needs the model: opt in with RUN_HIRES=1 in .env.
"""
import os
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
    with pytest.raises(PartitionError, match="broken.docx: the content is not a DOCX file"):
        partition_file(bad)


@pytest.mark.parametrize(("name", "content"), [
    ("scan.pdf", b"<html>error page</html>"), ("sheet.xlsx", b"\x00\x01\x02"),
    ("old.doc", b"%PDF-1.4"), ("photo.png", b"GIF89a"), ("pic.webp", b"RIFF1234WAVE"),
])
def test_wrong_start_is_refused_without_libmagic(tmp_path, name, content):
    """Checked from the file's first bytes: the same result on Windows without libmagic."""
    bad = tmp_path / name
    bad.write_bytes(content)
    suffix = name.rsplit(".", 1)[1].upper()
    with pytest.raises(PartitionError, match=f"{name}: the content is not a {suffix} file"):
        partition_file(bad)


def test_right_start_passes_the_first_check(tmp_path):
    from contract_review.pipeline.parsers.backend import _starts_like
    ok = tmp_path / "a.docx"
    ok.write_bytes(b"PK\x03\x04rest")
    webp = tmp_path / "a.webp"
    webp.write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
    assert _starts_like(ok, ".docx") and _starts_like(webp, ".webp")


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

@pytest.mark.opt_in("RUN_HIRES", reason="slow hi_res parsing")
def test_hi_res_returns_contract_tables_as_grids(contract_draft_pdf):
    tables = by_category(partition_file(contract_draft_pdf), "Table")
    assert len(tables) >= 4
    assert all(t.table_html and "<table>" in t.table_html for t in tables)
