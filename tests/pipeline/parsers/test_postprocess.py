"""parsers/postprocess.py: unstructured's elements -> blocks.

Part 1 builds elements by hand, shaped like unstructured's real output on the sample
contract (categories, positions on an 842pt page): every rule is checked on its own and
runs without unstructured. Part 2 runs unstructured itself on the contract and samples.
"""
from pathlib import Path

import pytest

from contract_review.pipeline.parsers.backend import RawElement
from contract_review.pipeline.parsers.base import ParseConfig, ParseContext
from contract_review.pipeline.parsers.postprocess import to_blocks

PAGE_H = 842.0


def el(category, text, page=1, top=None, **kw) -> RawElement:
    """An element; `top` places it on the page (gives it a bbox)."""
    if top is not None:
        kw.setdefault("bbox", (57.0, float(top), 400.0, float(top) + 10))
        kw.setdefault("page_height", PAGE_H)
    return RawElement(category=category, text=text, page=page, **kw)


def run(elements, filename="contract.pdf", **config):
    ctx = ParseContext(config=ParseConfig(**config), doc_id="d", path=Path(filename))
    return to_blocks(elements, ctx), ctx.warnings


def kinds(blocks):
    return [(b.kind, b.text) for b in blocks]


def headings(blocks):
    return [b.number or b.text for b in blocks if b.kind == "heading"]


# ======================= Part 1: rules, with hand-made elements =======================

# ---------- 1. clean ----------

def test_labelled_headers_and_footers_dropped():
    blocks, _ = run([el("Header", "Framework Agreement"), el("NarrativeText", "Body."),
                     el("Footer", "Legal Terms | Page 3 of 10")])
    assert kinds(blocks) == [("text", "Body.")]


def test_unlabelled_running_text_in_margin_dropped():
    # Same text at the bottom of every page, but unstructured called it NarrativeText.
    els = []
    for p in (1, 2, 3):
        els += [el("NarrativeText", f"Clause text on page {p}.", p, top=300),
                el("NarrativeText", "Mock contract draft - fictional parties", p, top=810)]
    blocks, _ = run(els)
    assert [b.text for b in blocks] == [f"Clause text on page {p}." for p in (1, 2, 3)]


def test_one_off_note_in_margin_is_kept():
    blocks, _ = run([el("NarrativeText", "Note: draft for discussion only.", 1, top=810),
                     el("NarrativeText", "Body.", 2, top=300)])
    assert "Note: draft for discussion only." in [b.text for b in blocks]


def test_stray_numbers_dropped():
    # The contents table read cell by cell gives bare page numbers.
    blocks, _ = run([el("UncategorizedText", "3"), el("UncategorizedText", "2.1"),
                     el("NarrativeText", "Real text.")])
    assert kinds(blocks) == [("text", "Real text.")]


def test_symbol_glyph_fixed_everywhere():
    blocks, _ = run([el("NarrativeText", "‡ 95% against confirmed delivery date")])
    assert blocks[0].text == "≥ 95% against confirmed delivery date"


# ---------- 2. headings ----------

DRAFT_LIKE = [
    el("Title", "Framework Manufacturing, Services and Sustainability Agreement", 1),
    el("Title", "1 October 2026", 1),                       # cover field, looks numbered
    el("ListItem", "1. Front Matter and Interpretive Principles", 3),   # unstructured: list!
    el("NarrativeText", "This Agreement establishes the framework.", 3),
    el("ListItem", "2. Legal Terms", 3),
    el("Title", "2.1 Definitions; Order of Precedence", 3),
    el("NarrativeText", "Affiliate means any entity under common control.", 3),
    el("Title", "4.2 Service Levels; Reporting; Remedies", 8),
    el("Title", "5 business days", 8),                       # a table cell, looks numbered
    el("ListItem", "5. Sustainability Terms", 9),
    el("Title", "5.1 Environmental Management", 9),
]


def test_outline_keeps_only_the_real_headings():
    blocks, _ = run(DRAFT_LIKE)
    assert headings(blocks) == ["1", "2", "2.1", "4.2", "5", "5.1"]
    first = next(b for b in blocks if b.kind == "heading")
    assert first.text == "Front Matter and Interpretive Principles"      # not "October 2026"
    assert ("text", "1 October 2026") in kinds(blocks)
    assert ("text", "5 business days") in kinds(blocks)


def test_heading_levels_from_numbers():
    blocks, _ = run(DRAFT_LIKE)
    assert {b.number: b.level for b in blocks if b.kind == "heading"} == {
        "1": 1, "2": 1, "2.1": 2, "4.2": 2, "5": 1, "5.1": 2}


def test_one_missed_heading_does_not_break_the_outline():
    # unstructured read "3.2" as plain text: 3.3 and everything after must still be headings.
    blocks, _ = run([el("Title", "3.1 Specifications"),
                     el("NarrativeText", "3.2 Quality Management"),
                     el("Title", "3.3 Forecasts"), el("ListItem", "4. Service Terms"),
                     el("Title", "4.1 Commissioning")])
    assert headings(blocks) == ["3.1", "3.3", "4", "4.1"]


@pytest.mark.parametrize(("last", "new", "ok"), [
    ((3, 3), (3, 4), True), ((3, 3), (4,), True), ((3,), (3, 1), True),     # exactly next
    ((2, 1), (4, 2), True), ((3, 1), (3, 3), True),                         # small gap
    ((4, 2), (8,), False), ((4, 2), (1,), False), ((4, 2), (4, 2), False),  # "8 hours" ...
    ((4,), (4, 9), False), ((2,), (5, 7), False),                          # sub-number too high
])
def test_outline_continuation(last, new, ok):
    from contract_review.pipeline.parsers.postprocess import _continues
    assert _continues(last, new) is ok


def test_numbered_list_item_that_does_not_continue_stays_a_list():
    blocks, _ = run([el("Title", "4.1 Spares"), el("Title", "4.2 Reporting"),
                     el("ListItem", "1. Gearbox"), el("ListItem", "2. Blade bearing")])
    assert headings(blocks) == ["4.1", "4.2"]
    assert blocks[-1].kind == "list" and blocks[-1].text == "1. Gearbox\n2. Blade bearing"


def test_numbered_sentence_is_not_a_heading():
    blocks, _ = run([el("Title", "3.2 Quality"), el("Title", "3.3 Forecasts"),
                     el("Title", "3. Safety stock shall be rotated quarterly.")])
    assert headings(blocks) == ["3.2", "3.3"]


def test_unnumbered_titles_in_a_contract_are_text():
    # Figure labels, signature lines: as headings they would cut clauses off their section.
    blocks, _ = run([el("Title", "6.1 Schedules"), el("Title", "6.2 Execution"),
                     el("Title", "Northshore Energy Systems ApS"),
                     el("Title", "Name / Title / Date")])
    assert headings(blocks) == ["6.1", "6.2"]
    assert blocks[-1] .kind == "text"


def test_unnumbered_document_keeps_titles_as_headings():
    blocks, _ = run([el("Title", "Torque specifications", depth=0),
                     el("Title", "Bolt preparation", depth=1),
                     el("NarrativeText", "Clean all threads.")])
    assert [(b.text, b.level) for b in blocks if b.kind == "heading"] == [
        ("Torque specifications", 1), ("Bolt preparation", 2)]


# ---------- 3. tables ----------

SLA_HTML = ("<table><tr><td>Severity</td><td>Initial response</td></tr>"
            "<tr><td>P1 Critical</td><td>1 hour</td></tr></table>")


def test_table_becomes_row_sentences_with_caption_before():
    blocks, _ = run([el("NarrativeText", "Table 2 - Response targets"),
                     el("Table", "Severity Initial response P1 Critical 1 hour",
                        table_html=SLA_HTML, image_path="assets/d/table-8-1.jpg")])
    (table,) = blocks
    assert table.table.caption == "Table 2 - Response targets"
    assert table.table.row_text(0) == "Severity: P1 Critical; Initial response: 1 hour"
    assert table.source_image == "assets/d/table-8-1.jpg"


def test_caption_after_table_is_attached():
    blocks, _ = run([el("Table", "x", table_html=SLA_HTML),
                     el("FigureCaption", "Table 2 - Response targets")])
    assert [b.kind for b in blocks] == ["table"]
    assert blocks[0].table.caption == "Table 2 - Response targets"


def test_table_without_grid_is_text_with_warning():
    blocks, warnings = run([el("Table", "Severity P1 1 hour", page=8)])
    assert kinds(blocks) == [("text", "Severity P1 1 hour")]
    assert warnings == ["a table on page 8 came back without its grid: read as text"]


def test_ragged_table_warns():
    html = ("<table><tr><td>Severity</td><td>Targets</td></tr>"
            "<tr><td>Response</td><td>Resolution</td><td>x</td></tr></table>")
    _, warnings = run([el("Table", "t", table_html=html)])
    assert any("rows of different lengths" in w for w in warnings)


def test_excel_midnight_dates_cleaned():
    html = ("<table><tr><td>KPI</td><td>Since</td></tr>"
            "<tr><td>Availability</td><td>2025-01-01 00:00:00</td></tr></table>")
    blocks, _ = run([el("Table", "t", table_html=html)])
    assert blocks[0].table.row_text(0) == "KPI: Availability; Since: 2025-01-01"


# ---------- 4. figures ----------

def test_figure_labels_found_by_position_even_out_of_order():
    els = [el("NarrativeText", "Engineering changes shall be classified.", 5, top=250),
           el("NarrativeText", "Figure 1 - Controlled manufacturing flow", 5, top=308),
           el("Title", "Forecast", 5, bbox=(87, 370, 120, 377), page_height=PAGE_H),
           el("Title", "Material release", 5, bbox=(182, 370, 240, 377), page_height=PAGE_H),
           el("UncategorizedText", "→", 5, bbox=(160, 370, 170, 377), page_height=PAGE_H),
           el("NarrativeText", "The Supplier shall operate inspection.", 5, top=413),
           # unstructured returned this label after the footer:
           el("Title", "Pack & ship", 5, bbox=(513, 370, 556, 377), page_height=PAGE_H)]
    blocks, _ = run(els)
    assert [b.kind for b in blocks] == ["text", "image", "text"]
    fig = blocks[1].image
    assert fig.source == "vector" and fig.caption == "Figure 1 - Controlled manufacturing flow"
    assert fig.labels == ["Forecast", "Material release", "Pack & ship"]       # by x


def test_caption_without_labels_stays_for_the_picture():
    blocks, _ = run([el("FigureCaption", "Figure 3 - Nacelle", 2, top=100),
                     el("Image", "SERIAL 4471", 2, top=130, image_path="assets/d/img-2-1.jpg")])
    (image,) = blocks
    assert image.image.caption == "Figure 3 - Nacelle"
    assert image.image.ocr_text == "SERIAL 4471"
    assert image.source_image == "assets/d/img-2-1.jpg"


# ---------- 5. images ----------

def test_image_without_text_warns():
    blocks, warnings = run([el("Image", "", 4)])
    assert blocks == [] and "image on page 4 has no readable text" in warnings[0]


def test_image_described_when_saved_and_textless(tmp_path):
    from PIL import Image
    path = tmp_path / "photo.png"
    Image.new("RGB", (40, 40)).save(path)
    blocks, _ = run([el("Image", "", 4, image_path=str(path))],
                    image_describer=lambda img, ctx: "Blade root with visible crack")
    assert blocks[0].image.description == "Blade root with visible crack"


# ---------- 6. context: e-mail, sheets, slides ----------

def test_email_envelope_and_attachment():
    els = [el("NarrativeText", "Clause 4.2 is too aggressive.", None,
              subject="Review of 4.2", sender=["legal@example.com"],
              recipients=["contracts@example.com"], source_file="mail.eml"),
           el("Title", "1. Scope", None, source_file="spec.docx", attached_to="mail.eml"),
           el("Title", "2. Torque", None, source_file="spec.docx", attached_to="mail.eml")]
    blocks, _ = run(els, filename="mail.eml")
    assert [(b.kind, b.text, b.level) for b in blocks][:3] == [
        ("heading", "Email: Review of 4.2", 1),
        ("text", "From: legal@example.com; To: contracts@example.com", 0),
        ("text", "Clause 4.2 is too aggressive.", 0)]
    assert [(b.text, b.level) for b in blocks[3:]] == [
        ("Attachment: spec.docx", 2), ("Scope", 3), ("Torque", 3)]   # own numbering, deeper


def test_excel_sheet_heading_caption_and_format_warning():
    html = "<table><tr><td>KPI</td><td>Target</td></tr><tr><td>Availability</td>" \
           "<td>0.97</td></tr></table>"
    blocks, warnings = run([el("Title", "Service KPI targets", sheet="KPIs"),
                            el("Table", "t", table_html=html, sheet="KPIs")],
                           filename="kpis.xlsx")
    assert [b.kind for b in blocks] == ["heading", "table"]
    assert blocks[0].text == "Sheet: KPIs"
    assert blocks[1].table.caption == "Service KPI targets"
    assert any("97% is read as 0.97" in w for w in warnings)


def test_slide_heading_without_repeating_the_title():
    blocks, _ = run([el("NarrativeText", "Mention the P1 response time.", 1),
                     el("Title", "Service performance", 1),
                     el("NarrativeText", "Availability improved.", 2)], filename="deck.pptx")
    assert kinds(blocks) == [("heading", "Slide 1: Service performance"),
                             ("text", "Mention the P1 response time."),
                             ("heading", "Slide 2"), ("text", "Availability improved.")]


def test_fast_pdf_warns_that_tables_are_flat():
    from contract_review.pipeline.parsers.backend import PartitionConfig
    _, warnings = run([el("NarrativeText", "x")],
                      partition=PartitionConfig(strategy="fast"))
    assert "tables are not extracted as grids" in warnings[0]


# ---------- 7. joins ----------

def test_list_items_merged_and_page_break_rejoined():
    blocks, _ = run([el("ListItem", "spare parts;", 7), el("ListItem", "tooling.", 7),
                     el("NarrativeText", "The Supplier shall maintain sufficient", 7),
                     el("NarrativeText", "stock for the term.", 8)])
    assert kinds(blocks) == [("list", "spare parts;\ntooling."),
                             ("text", "The Supplier shall maintain sufficient stock for the term.")]


# ======================= Part 2: unstructured on real files =======================

def _real(path, strategy="hi_res"):
    pytest.importorskip("unstructured")
    from contract_review.pipeline.parsers.backend import PartitionConfig, partition_file
    cfg = ParseConfig(partition=PartitionConfig(strategy=strategy))
    ctx = ParseContext(config=cfg, doc_id="d", path=Path(path))
    return to_blocks(partition_file(path, cfg.partition), ctx), ctx.warnings


def test_contract_fast_headings_figure_and_noise(contract_draft_pdf):
    blocks, _ = _real(contract_draft_pdf, "fast")
    assert headings(blocks) == ["1", "2", "2.1", "2.2", "2.3", "3", "3.1", "3.2", "3.3", "4",
                                "4.1", "4.2", "5", "5.1", "5.2", "6", "6.1", "6.2", "6.3"]
    (fig,) = [b.image for b in blocks if b.kind == "image"]
    assert fig.labels == ["Forecast", "Material release", "Build & inspect",
                          "Factory acceptance", "Pack & ship"]
    text = " ".join(b.text for b in blocks)
    assert "Mock contract draft for interview" not in text and "‡" not in text


def test_word_sample(samples):
    blocks, warnings = _real(samples / "spares.docx")
    assert not any("CONFIDENTIAL" in b.text for b in blocks)
    (table,) = [b.table for b in blocks if b.kind == "table"]
    assert table.caption == "Table 1 - Spare part stock"
    assert table.row_text(0) == "Part: Gearbox; Stock / Min: 2; Stock / Max: 4"
    assert not warnings


def test_excel_sample(samples):
    blocks, _ = _real(samples / "kpis.xlsx")
    kpi, regions = (b.table for b in blocks if b.kind == "table")
    assert kpi.caption == "Service KPI targets"
    assert kpi.row_text(0) == "KPI: Availability; Target: 0.97; Since: 2025-01-01"
    assert regions.row_text(0) == "Region: North; Technicians: 12"


def test_email_sample(samples):
    blocks, _ = _real(samples / "comments.eml")
    assert blocks[0].text == "Email: Review comments on clause 4.2"
    assert "Attachment: lead_times.csv" in [b.text for b in blocks if b.kind == "heading"]
    rows = [b.table.row_text(0) for b in blocks if b.kind == "table"]
    assert rows == ["Severity: P1; Proposed: 2 hours", "Part: Gearbox; Lead time: 12 weeks"]


def test_html_sample_with_merged_cells_warns(samples):
    _, warnings = _real(samples / "sla.html")
    assert any("rows of different lengths" in w for w in warnings)
