"""parsers/pdf_tables.py: table cells from the PDF's text layer replace OCR'd cells.

The sample draft's tables are read with pdfplumber; hi_res's Table elements are built by
hand (no unstructured, no models), placed where hi_res puts them in pixels.
"""
from pathlib import Path

import pytest

pytest.importorskip("pdfplumber")

from contract_review.pipeline.parsers.backend import RawElement  # noqa: E402
from contract_review.pipeline.parsers.pdf_tables import (  # noqa: E402
    attach_text_layer_tables,
    text_layer_tables,
)

DRAFT = Path(__file__).parents[1] / "data" / "drafts" / "contract_draft.pdf"
PIXELS = 2200.0                   # hi_res page height in pixels (any scale works)


@pytest.fixture(scope="module")
def tables():
    if not DRAFT.exists():
        pytest.skip("sample draft not found")
    return text_layer_tables(DRAFT)


def test_schedules_table_read_exactly(tables):
    (schedules,) = [t for t in tables[10] if t.rows[0][0] == "Schedule"]
    assert schedules.rows[0] == ["Schedule", "Document", "Purpose"]
    assert [r[0] for r in schedules.rows[1:]] == ["1", "2", "3", "4", "5", "6"]
    assert schedules.rows[1][1] == "Product description and commercial model"
    assert "\n" not in schedules.rows[1][2]                   # cell lines joined


def test_cover_page_is_not_a_table(tables):
    assert 1 not in tables                                     # one column: not a grid


def _hires_table(t, *, shift=0.0, text="x"):
    scale = PIXELS / t.page_height
    box = tuple(v * scale for v in (t.bbox[0], t.bbox[1] + shift, t.bbox[2], t.bbox[3] + shift))
    return RawElement(category="Table", text=text, page=t.page, table_html="<table/>",
                      bbox=box, page_height=PIXELS)


def test_table_at_the_same_place_gets_the_text_layer_cells(tables):
    t = tables[10][0]
    other = RawElement(category="NarrativeText", text="The Schedules form part.", page=10)
    out = attach_text_layer_tables(DRAFT, [other, _hires_table(t, shift=4)])
    assert out[0] is other
    assert out[1].table_rows == t.rows


def test_table_elsewhere_on_the_page_keeps_its_ocr_grid(tables):
    t = tables[10][0]
    far = _hires_table(t, shift=t.bbox[3] - t.bbox[1] + 50)   # below the table
    (out,) = attach_text_layer_tables(DRAFT, [far])
    assert out.table_rows is None


def test_without_a_box_the_words_decide(tables):
    t = tables[10][0]
    words = " ".join(" ".join(r) for r in t.rows)
    el = RawElement(category="Table", text=words, page=10)
    (out,) = attach_text_layer_tables(DRAFT, [el])
    assert out.table_rows == t.rows


def test_no_pdfplumber_means_no_change(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_pdfplumber(name, *a, **kw):
        if name == "pdfplumber":
            raise ImportError(name)
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_pdfplumber)
    el = RawElement(category="Table", text="x", page=10)
    assert attach_text_layer_tables(DRAFT, [el]) == [el]
