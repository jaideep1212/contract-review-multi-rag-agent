"""parsers/base.py: table cleaning, headings, plain-text splitting. No files, no OCR."""
import pytest

from contract_review.common.models import ImageInfo, TableData
from contract_review.pipeline.parsers.base import (
    Block,
    ParseConfig,
    ParseContext,
    heading,
    html_table_rows,
    image_block,
    looks_like_heading_text,
    merge_list_items,
    merge_tables,
    normalize_table,
    text_to_blocks,
)

# ---------- normalize_table ----------

def test_cells_cleaned_and_empty_rows_and_columns_dropped():
    t = normalize_table([["Metric", "", "Target"],
                         ["On-time\ndelivery", "", "  95%  "],
                         ["", "", ""]])
    assert t.header == ["Metric", "Target"]
    assert t.rows == [["On-time delivery", "95%"]]


def test_merged_header_and_vertical_merge():
    t = normalize_table([["Severity", "Targets", None], [None, "Response", "Resolution"],
                         ["P1", "1 hour", "5 days"], [None, "2 hours", "6 days"]])
    assert t.header == ["Severity", "Targets / Response", "Targets / Resolution"]
    assert t.rows[1] == ["P1", "2 hours", "6 days"]           # P1 carried down
    assert t.row_text(1) == ("Severity: P1; Targets / Response: 2 hours; "
                             "Targets / Resolution: 6 days")


def test_repeated_group_header_from_excel_or_word():
    t = normalize_table([["Part", "Stock", "Stock"], ["Part", "Min", "Max"], ["Gearbox", "2", "4"]])
    assert t.header == ["Part", "Stock / Min", "Stock / Max"]


def test_second_row_with_numbers_is_data_not_header():
    t = normalize_table([["Metric", "Q1", None], ["OTD", "95", "96"], ["Yield", "97", "98"]])
    assert t.header[0] == "Metric" and t.rows[0][0] == "OTD"


def test_key_value_table():
    t = normalize_table([["EFFECTIVE DATE", "1 October 2026"], ["TERM", "36 months"]])
    assert t.key_value and t.header == ["Field", "Value"]
    assert [t.row_text(i) for i in range(2)] == ["EFFECTIVE DATE: 1 October 2026",
                                                 "TERM: 36 months"]


def test_headerless_numeric_table_gets_generic_columns():
    t = normalize_table([["1", "2", "3"], ["4", "5", "6"]])
    assert t.header == ["Column 1", "Column 2", "Column 3"]
    assert len(t.rows) == 2


def test_duplicate_headers_made_unique():
    t = normalize_table([["Notes", "Notes"], ["a", "b"], ["c", "d"]])
    assert t.header == ["Notes", "Notes (2)"]


def test_caption_kept():
    assert normalize_table([["A", "B"], ["x", "y"]], caption="Table 1").caption == "Table 1"


@pytest.mark.parametrize("raw", [[], [[]], [["", ""], [None, ""]]])
def test_empty_input_gives_none(raw):
    assert normalize_table(raw) is None


# ---------- merge_tables (table continued on the next page) ----------

A = TableData(header=["Severity", "Response"], rows=[["P1", "1 hour"]], caption="SLA")


def test_merge_drops_repeated_header():
    b = TableData(header=["Severity", "Response"], rows=[["P2", "4 hours"]])
    merged = merge_tables(A, b)
    assert merged.rows == [["P1", "1 hour"], ["P2", "4 hours"]] and merged.caption == "SLA"


def test_merge_without_repeated_header_keeps_first_row_as_data():
    b = TableData(header=["P2", "4 hours"], rows=[["P3", "1 day"]])
    assert merge_tables(A, b).rows == [["P1", "1 hour"], ["P2", "4 hours"], ["P3", "1 day"]]


def test_tables_with_different_widths_are_not_merged():
    b = TableData(header=["A", "B", "C"], rows=[["1", "2", "3"]])
    assert merge_tables(A, b) is None


# ---------- html_table_rows ----------

def test_html_colspan_rowspan_become_none():
    bs4 = pytest.importorskip("bs4")
    html = """<table>
      <tr><th rowspan="2">Severity</th><th colspan="2">Targets</th></tr>
      <tr><th>Response</th><th>Resolution</th></tr>
      <tr><td>P1</td><td>1 hour</td><td>5 days</td></tr></table>"""
    grid = html_table_rows(bs4.BeautifulSoup(html, "html.parser").find("table"))
    assert grid == [["Severity", "Targets", None], [None, "Response", "Resolution"],
                    ["P1", "1 hour", "5 days"]]
    assert normalize_table(grid).header == ["Severity", "Targets / Response",
                                            "Targets / Resolution"]


# ---------- headings ----------

@pytest.mark.parametrize(("text", "number", "level", "title"), [
    ("2. Legal Terms", "2", 1, "Legal Terms"),
    ("2.1 Definitions; Contract Structure", "2.1", 2, "Definitions; Contract Structure"),
    ("4.2.1   Response  times", "4.2.1", 3, "Response times"),
])
def test_numbered_heading(text, number, level, title):
    h = heading(text, page=1)
    assert (h.number, h.level, h.text) == (number, level, title)


def test_unnumbered_heading_uses_fallback_level():
    h = heading("Torque specifications", page=None, fallback_level=2)
    assert h.number is None and h.level == 2


@pytest.mark.parametrize(("text", "expected"), [
    ("3.3 Forecasts; Capacity; Inventory", True),
    ("3. Safety stock shall be rotated, protected from obsolescence.", False),   # sentence
    ("Forecasts", False),                                                        # no number
    ("3.3 " + "x" * 120, False),                                                 # too long
])
def test_looks_like_heading_text(text, expected):
    assert looks_like_heading_text(text) is expected


# ---------- blocks, context ----------

def test_image_without_readable_text_gives_no_block():
    assert image_block(ImageInfo(source="raster"), 1) is None
    assert image_block(ImageInfo(source="vector", caption="Figure 1"), 1).text == "Figure 1"


def test_list_items_merged_per_page():
    blocks = merge_list_items([Block("list", "a", 1), Block("list", "b", 1),
                               Block("list", "c", 2), Block("text", "t", 2)])
    assert [(b.kind, b.text) for b in blocks] == [("list", "a\nb"), ("list", "c"), ("text", "t")]


def test_warnings_are_not_repeated():
    ctx = ParseContext(config=ParseConfig(), doc_id="d", path=None)
    for _ in range(3):
        ctx.warn("scanned pages found")
    assert ctx.warnings == ["scanned pages found"]


def test_config_is_frozen():
    with pytest.raises(AttributeError):
        ParseConfig().ocr_dpi = 100


# ---------- text_to_blocks ----------

def test_plain_text_to_blocks():
    text = ("4.2 Service Levels\nResponse is measured\nper ticket.\n\n"
            "- reported monthly\n- credits capped\n\n"
            "Severity\tResponse\nP1\t1 hour\n")
    blocks = text_to_blocks(text)
    assert [b.kind for b in blocks] == ["heading", "text", "list", "table"]
    assert blocks[0].number == "4.2"
    assert blocks[1].text == "Response is measured per ticket."
    assert blocks[3].table.row_text(0) == "Severity: P1; Response: 1 hour"
