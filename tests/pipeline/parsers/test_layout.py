"""parsers/layout.py: positioned lines -> headings, paragraphs, lists, figures.

Lines are built by hand with the measurements of the sample contract:
body 9.2pt, subsection headings 12.5pt bold, section headings 17pt bold,
line gap inside a paragraph ~3pt, gap between paragraphs ~8pt.
"""
from contract_review.pipeline.parsers.base import Block, ParseConfig
from contract_review.pipeline.parsers.layout import (
    Line,
    body_font_size,
    join_lines,
    lines_to_blocks,
    merge_across_pages,
)

CFG = ParseConfig()
BODY = 9.2


class Page:
    """Stacks lines top to bottom: gap() before a line sets the vertical space above it."""

    def __init__(self) -> None:
        self.lines: list[Line] = []
        self.y = 80.0

    def add(self, text, size=BODY, gap=3.0, **kw) -> "Page":
        top = self.y + (gap if self.lines else 0)
        self.lines.append(Line(text=text, top=top, bottom=top + size, size=size, page=1, **kw))
        self.y = top + size
        return self

    def blocks(self, placed=None, body=BODY):
        return lines_to_blocks(1, self.lines, placed or [], body, CFG)


def kinds(blocks):
    return [b.kind for b in blocks]


# ---------- body size ----------

def test_body_size_is_the_size_with_most_text():
    lines = (Page().add("Short heading", size=17, bold=True)
             .add("A long body line with many characters in it", size=9.2)
             .add("Another long body line with many characters", size=9.2).lines)
    assert body_font_size(lines) == 9.2


# ---------- paragraphs ----------

def test_lines_join_into_paragraphs_split_on_larger_gap():
    blocks = (Page().add("The Supplier shall manufacture Products")
              .add("strictly in accordance with Specifications.")
              .add("The Supplier shall maintain control.", gap=8.3).blocks())
    assert kinds(blocks) == ["text", "text"]
    assert blocks[0].text == ("The Supplier shall manufacture Products "
                              "strictly in accordance with Specifications.")


def test_one_line_clauses_stay_separate():
    # Every gap on the page is a paragraph gap: nothing may be merged.
    p = Page()
    for i in range(4):
        p.add(f"Clause {i}: the Supplier shall comply.", gap=8.3)
    assert len(p.blocks()) == 4


def test_size_change_starts_new_paragraph():
    blocks = Page().add("Body text line").add("Small note text", size=7.9).blocks()
    assert kinds(blocks) == ["text", "text"]


def test_bold_defined_term_after_sentence_end_starts_new_paragraph():
    # "Deliverables means" follows "Affiliate means ..." with no extra spacing.
    blocks = (Page().add("Affiliate means any entity under common control.", bold_lead=True)
              .add("Deliverables means Products, documentation and", bold_lead=True)
              .add("other materials.").blocks())
    assert [b.text.split(" means")[0] for b in blocks] == ["Affiliate", "Deliverables"]


def test_bold_word_mid_sentence_does_not_split():
    blocks = (Page().add("The Supplier shall provide the")
              .add("Deliverables listed in Schedule 1.", bold_lead=True).blocks())
    assert len(blocks) == 1


# ---------- headings ----------

def test_bold_bigger_line_is_heading_with_number_and_level():
    blocks = (Page().add("2. Legal Terms", size=17, bold=True)
              .add("2.1 Definitions; Order of Precedence", size=12.5, bold=True, gap=8)
              .add("Affiliate means any entity.", gap=8).blocks())
    assert kinds(blocks) == ["heading", "heading", "text"]
    assert [(b.number, b.level, b.text) for b in blocks[:2]] == [
        ("2", 1, "Legal Terms"), ("2.1", 2, "Definitions; Order of Precedence")]


def test_numbered_body_line_is_not_heading():
    # Page 6 of the sample: a wrapped body line starts with "3. Safety stock ...".
    blocks = (Page().add("components where listed in Schedule")
              .add("3. Safety stock shall be rotated quarterly.").blocks())
    assert kinds(blocks) == ["text"]


def test_bold_body_size_line_is_not_heading():
    blocks = Page().add("Important: read carefully.", bold=True).blocks()
    assert kinds(blocks) == ["text"]


def test_wrapped_heading_is_joined():
    blocks = (Page().add("4.1 Commissioning; Preventive Maintenance;", size=12.5, bold=True)
              .add("Field Support", size=12.5, bold=True, gap=2).blocks())
    assert kinds(blocks) == ["heading"]
    assert blocks[0].text == "Commissioning; Preventive Maintenance; Field Support"


def test_consecutive_numbered_headings_stay_separate():
    blocks = (Page().add("3.2 Quality Management", size=12.5, bold=True)
              .add("3.3 Forecasts; Capacity", size=12.5, bold=True, gap=2).blocks())
    assert [b.number for b in blocks] == ["3.2", "3.3"]


def test_unnumbered_heading_level_from_size():
    blocks = (Page().add("Torque specifications", size=16, bold=True)
              .add("Bolt preparation", size=12.5, bold=True, gap=8)
              .add("Clean all threads.", gap=8).blocks())
    assert [(b.number, b.level) for b in blocks[:2]] == [(None, 1), (None, 2)]


# ---------- lists ----------

def test_bullets_become_one_list_with_wrapped_items():
    blocks = (Page().add("Monthly reporting shall include:")
              .add("• open tickets and")
              .add("closed tickets;")                         # wrapped bullet continues
              .add("• spare-part consumption.").blocks())
    assert kinds(blocks) == ["text", "list"]
    assert blocks[1].text == "• open tickets and closed tickets;\n• spare-part consumption."


# ---------- figures ----------

def test_drawn_figure_keeps_caption_and_labels():
    blocks = (Page().add("Engineering changes are classified.")
              .add("Figure 1 - Controlled manufacturing flow", size=9.0, bold=True, gap=8)
              .add("Forecast Material release", size=7.7, gap=50,
                   segments=["Forecast", "→", "Material release"])   # arrow is noise
              .add("The Supplier shall operate inspection.", gap=40).blocks())
    assert kinds(blocks) == ["text", "image", "text"]
    fig = blocks[1].image
    assert fig.source == "vector" and fig.caption == "Figure 1 - Controlled manufacturing flow"
    assert fig.labels == ["Forecast", "Material release"]


# ---------- tables placed between paragraphs ----------

def test_placed_blocks_are_ordered_by_position():
    page = Page().add("Paragraph above.").add("Paragraph below.", gap=120)
    table = Block("table", "| A |", 1)
    blocks = page.blocks(placed=[(120.0, table)])               # table sits between them
    assert [b.text for b in blocks] == ["Paragraph above.", "| A |", "Paragraph below."]


# ---------- OCR lines (no font information) ----------

def test_ocr_heading_by_pattern_and_paragraph_despite_height_wobble():
    p = Page()
    p.add("3.3 Forecasts; Capacity", size=14, ocr=True)
    p.add("The Buyer may provide a rolling", size=11.5, ocr=True, gap=8)
    p.add("twelve-month forecast for planning.", size=10.0, ocr=True)   # height wobbles
    blocks = p.blocks(body=11.0)
    assert kinds(blocks) == ["heading", "text"] and blocks[0].number == "3.3"
    assert blocks[1].text.endswith("twelve-month forecast for planning.")


# ---------- joining ----------

def test_join_keeps_compound_hyphen():
    lines = Page().add("long-").add("lead components").lines
    assert join_lines(lines) == "long-lead components"


def test_paragraph_split_by_page_break_is_rejoined():
    blocks = merge_across_pages([
        Block("text", "The Supplier shall maintain sufficient spare", 7),
        Block("text", "parts for the term.", 8),
        Block("text", "New paragraph starts here.", 8),
    ])
    assert [b.text for b in blocks] == [
        "The Supplier shall maintain sufficient spare parts for the term.",
        "New paragraph starts here."]


def test_finished_sentence_is_not_joined_across_pages():
    blocks = merge_across_pages([Block("text", "Ends here.", 1), Block("text", "lower start", 2)])
    assert len(blocks) == 2
