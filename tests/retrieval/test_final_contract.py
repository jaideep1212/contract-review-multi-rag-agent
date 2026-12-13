"""retrieval/final_contract.py: from the reviewer's workbook to the final Word contract.

The workbook is made by the real converter (excel_report.py) from a small report document; a
fake model stands in for the AI, so no API key, network or cost is involved.
"""
import csv
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("openpyxl")
pytest.importorskip("docx")

from docx import Document  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

from contract_review.retrieval import final_contract as fc  # noqa: E402
from contract_review.retrieval.excel_report import write_workbook  # noqa: E402
from contract_review.retrieval.final_contract import (  # noqa: E402
    ContractText,
    TextScore,
    check_instructions,
    main,
    needs_tidy,
    read_workbook,
)
from contract_review.retrieval.report_document import SHEET_COLUMNS  # noqa: E402


def row(pid, clause, heads, text, passage, score, part="text", layout=None,
        passage_layout=None):
    return {"id": pid, "clause": clause, "draft_text": text, "part": part,
            "headings_text": " > ".join(heads), "layout": layout,
            "matches": [{"text": passage, "score": score, "band": "close",
                         "layout": passage_layout}] if passage else [],
            "reviewer": {"instructions": ""},
            "generated": {"text": None, "confidence": None, "reason": None}}


def sheet(name, rows):
    return {"id": name.lower(), "name": name, "title": name,
            "columns": [dict(c) for c in SHEET_COLUMNS], "rows": rows}


DOC = {"settings": {"close_match_limit": 0.7, "instructions_required_below": 0.8},
       "choices": {}, "sheets": [
    sheet("Legal", [
        row("P1", "Clause 2.3 - Liability", ["2 Legal Terms", "2.3 Liability"],
            "Aggregate liability is capped at 100% of the annual contract value.",
            "Aggregate liability is capped at 200% of the annual contract value.", 0.95)]),
    sheet("Manufacturing", []),
    sheet("Service", [
        row("P2", "Clause 4.2 - Service Levels", ["4 Service Terms", "4.2 Service Levels"],
            "The Supplier shall respond to P1 incidents within two hours.",
            "The Supplier shall respond to P1 incidents within one hour.", 0.92),
        row("P3", "Clause 4.2 - Service Levels (one row of a table)",
            ["4 Service Terms", "4.2 Service Levels"],
            "Severity: P1; Initial response: 1 hour; Target workaround: 8 hours",
            "Immediate intake and coordinated restoration activity", 0.84, "table_row")]),
    sheet("Sustainability", [
        row("P4", "Clause 5.2 - Packaging", ["5 Sustainability", "5.2 Packaging"],
            "Packaging must be free of PVC.", "Claims should be supported by evidence.", 0.57),
        row("P5", "Clause 5.3 - Reporting", ["5 Sustainability", "5.3 Reporting"],
            "Signed for the Buyer: Name / Title / Date", None, None)])]}


def workbook(tmp_path, instructions: dict[str, str] | None = None):
    path = write_workbook(DOC, tmp_path / "contract_draft_report_20261209-091500.xlsx")
    wb = load_workbook(path)
    for ws in wb.worksheets:
        header = [c.value for c in ws[4]]
        if "Id" not in header:
            continue
        for r in range(5, ws.max_row + 1):
            pid = ws.cell(row=r, column=header.index("Id") + 1).value
            if pid in (instructions or {}):
                ws.cell(row=r, column=header.index("Instructions") + 1,
                        value=instructions[pid])
    wb.save(path)
    return path


ALL = {"P2": "Change the response time to one hour.", "P4": "Keep it as it is.",
       "P5": "Keep the signature block for the Buyer."}


class FakeComparer:
    """Writes 'NEW: <instructions>' (or 'TIDY: <text>') and scores 0.9."""

    def __init__(self, config=None, fail=()):
        self.config = SimpleNamespace(model="gpt-6.2-astra", workers=2, max_tokens=8000)
        self.calls, self.input_tokens, self.output_tokens = 0, 0, 0
        self.call_log, self.asked, self.fail = [], [], set(fail)
        self.estimated_cost_usd = 0.01

    def ask(self, system, content, fmt, *, max_tokens=None, purpose="", item=""):
        from datetime import datetime

        from contract_review.retrieval.compare import CallRecord
        self.asked.append((purpose, item))
        self.calls += 1
        self.input_tokens += 100
        self.output_tokens += 20
        self.call_log.append(CallRecord(datetime.now(), 0.1, self.config.model, purpose, item,
                                        "ok", 100, 0, 20, 0, 0.001))
        if item.split()[0] in self.fail and purpose != "score clause":
            return None, "the model declined to answer"
        if fmt is TextScore:
            return TextScore(score=0.9, reason="Does what was asked."), None
        if purpose == "write clause":
            return ContractText(text="NEW: " + content.split("INSTRUCTIONS:\n")[1]), None
        return ContractText(text="TIDY: " + content.split("EXTRACTED TEXT:\n")[1]), None


@pytest.fixture(autouse=True)
def own_environment(monkeypatch):
    """Settings files load into os.environ: keep each test's values to itself."""
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in ("INSTRUCTIONS_REQUIRED_BELOW", "LLM_MODEL", "DRAFT_STORE_ENABLED"):
        os.environ.pop(var, None)
    os.environ["DRAFT_STORE_ENABLED"] = "false"   # the tests below with a store switch it on


@pytest.fixture
def fake(monkeypatch):
    from contract_review.retrieval import compare as compare_module
    made = []

    def factory(config=None, **kw):
        made.append(FakeComparer(config))
        return made[-1]
    monkeypatch.setattr(compare_module, "ClauseComparer", factory)
    return made


def run(path, tmp_path, *extra):
    env = tmp_path / "test.env"
    if not env.exists():
        env.write_text("LLM_MODEL=gpt-6.2-astra\n")
    return main([str(path), "--env-file", str(env), *extra])


# ---------- Reading and the first check ----------

def test_reads_every_row_in_the_drafts_order(tmp_path):
    parts = read_workbook(workbook(tmp_path))
    assert [p.id for p in parts] == ["P1", "P2", "P3", "P4", "P5"]
    p3 = parts[2]
    assert (p3.sheet, p3.part, p3.headings) == ("Service", "table_row",
                                                ["4 Service Terms", "4.2 Service Levels"])
    assert parts[4].score is None and parts[0].score == 0.95


def test_rows_below_080_need_instructions(tmp_path):
    parts = read_workbook(workbook(tmp_path))
    assert [p.id for p in check_instructions(parts, 0.80)] == ["P4", "P5"]   # 0.57, none
    parts = read_workbook(workbook(tmp_path, ALL))
    assert check_instructions(parts, 0.80) == []


def test_nothing_starts_while_instructions_are_missing(tmp_path, fake, capsys):
    path = workbook(tmp_path, {"P2": "Change to one hour."})         # P4 and P5 still empty
    before = path.read_bytes()
    assert run(path, tmp_path) == 1
    err = capsys.readouterr().err
    assert "Not started: 2 clause part(s) have a similarity score below 0.80" in err
    assert "Sustainability, row 5: Clause 5.2 - Packaging (0.57)" in err
    assert "Sustainability, row 6: Clause 5.3 - Reporting (no match)" in err
    assert fake == []                                     # no AI connection was even made
    assert not list(tmp_path.glob("*.docx")) and path.read_bytes() == before


def test_the_limit_comes_from_the_settings(tmp_path, fake):
    env = tmp_path / "test.env"
    env.write_text("LLM_MODEL=gpt-6.2-astra\nINSTRUCTIONS_REQUIRED_BELOW=0.5\n")
    assert run(workbook(tmp_path), tmp_path) == 1                   # P5 has no score at all
    env.write_text("INSTRUCTIONS_REQUIRED_BELOW=high\n")
    os.environ.pop("INSTRUCTIONS_REQUIRED_BELOW", None)
    with pytest.raises(ValueError, match="must be a number"):
        fc.instructions_required_below(env)


# ---------- Writing the contract ----------

def test_full_run_writes_word_workbook_and_usage(tmp_path, fake, capsys):
    path = workbook(tmp_path, ALL)
    assert run(path, tmp_path) == 0
    (comparer,) = fake
    # P1 kept without AI; P2, P4, P5 instructed; P3 a table row -> tidied; each AI text scored
    purposes = sorted(p for p, _ in comparer.asked)
    assert purposes == ["score clause"] * 4 + ["tidy clause"] + ["write clause"] * 3
    assert not any(item.startswith("P1 ") for _, item in comparer.asked)

    (word,) = tmp_path.glob("contract_draft_final_contract_*.docx")
    paras = [(p.style.name, p.text) for p in Document(word).paragraphs]
    texts = [t for _, t in paras]
    assert paras[0] == ("Title", "Final contract")
    assert texts.index("2 Legal Terms") < texts.index("2.3 Liability") < texts.index(
        "Aggregate liability is capped at 100% of the annual contract value.")
    assert ("Heading 1", "4 Service Terms") in paras and ("Heading 2", "4.2 Service Levels") \
        in paras
    assert texts.count("4 Service Terms") == 1                      # heading not repeated
    assert "NEW: Change the response time to one hour." in texts
    assert ("Normal", "TIDY: Severity: P1; Initial response: 1 hour; Target workaround: "
                      "8 hours") in paras          # a table row without its cells: a sentence
    assert texts.index("NEW: Change the response time to one hour.") < texts.index(
        "NEW: Keep it as it is.")                                   # the draft's order

    ws = load_workbook(path)["Service"]
    header = [c.value for c in ws[4]]
    g, c = header.index("Generated text") + 1, header.index("Confidence score") + 1
    assert ws.cell(row=5, column=g).value == "NEW: Change the response time to one hour."
    assert ws.cell(row=5, column=c).value == 0.9
    assert ws.cell(row=5, column=c).comment.text == "Does what was asked."
    legal = load_workbook(path)["Legal"]
    assert legal.cell(row=5, column=c).value == 1.0
    assert legal.cell(row=5, column=c).comment.text.startswith("Draft text kept unchanged")

    (usage,) = tmp_path.glob("contract_draft_contract_usage_*.csv")
    rows = list(csv.DictReader(usage.open(encoding="utf-8-sig")))
    assert len(rows) == 9 and rows[-1]["call"] == "TOTAL"
    screen = capsys.readouterr().out
    assert "writes 4 of 5 part(s)" in screen
    assert "3 rewritten as instructed, 1 tidied, 1 kept unchanged, 0 failed" in screen


def test_a_failed_part_keeps_the_draft_text_and_says_so_outside_the_contract(
        tmp_path, monkeypatch, capsys):
    from contract_review.retrieval import compare as compare_module
    fake = FakeComparer(fail={"P2"})
    monkeypatch.setattr(compare_module, "ClauseComparer", lambda config=None, **kw: fake)
    path = workbook(tmp_path, ALL)
    assert run(path, tmp_path) == 1                                 # finished, but not clean
    assert sum(item.startswith("P2") for _, item in fake.asked) == 2   # tried twice
    (word,) = tmp_path.glob("*.docx")
    texts = [p.text for p in Document(word).paragraphs]
    assert "The Supplier shall respond to P1 incidents within two hours." in texts
    assert not any("AI rewrite" in t or "Prepared from" in t for t in texts)  # contract only
    ws = load_workbook(path)["Service"]
    header = [c.value for c in ws[4]]
    c = header.index("Confidence score") + 1
    g = header.index("Generated text") + 1
    assert ws.cell(row=5, column=c).value is None
    assert "Not written: the model declined to answer" in ws.cell(row=5, column=c).comment.text
    assert ws.cell(row=5, column=g).value.startswith("NOT WRITTEN - the draft text is in")
    err = capsys.readouterr().err
    assert "1 part(s) could not be written" in err and "instructions are NOT applied" in err
    assert "Service, row 5: Clause 4.2 - Service Levels" in err


def test_a_failed_write_is_tried_once_more(tmp_path):
    class Flaky(RowComparer):
        def ask(self, system, content, fmt, **kw):
            self.n = getattr(self, "n", 0) + 1
            if fmt is fc.TableRowText and self.n == 1:
                return None, "the API call failed (Timeout)"
            return super().ask(system, content, fmt, **kw)
    comparer = Flaky(["2", "Quality", "Same."])
    parts = fc.write_contract(read_workbook(table_workbook(tmp_path, {"P3": "x", "P6": "y"})),
                              comparer, workers=1)
    assert parts[2].how == "instructed" and parts[2].cells == ["2", "Quality", "Same."]


def test_open_workbook_gets_a_copy(tmp_path, fake, monkeypatch):
    from openpyxl.workbook.workbook import Workbook
    path = workbook(tmp_path, ALL)
    original = Workbook.save

    def locked(self, filename):
        if str(filename) == str(path):
            raise PermissionError("in use")
        return original(self, filename)
    monkeypatch.setattr(Workbook, "save", locked)
    assert run(path, tmp_path) == 0
    assert (tmp_path / f"{path.stem}_with_generated_text.xlsx").exists()


def test_without_ai_needed_no_model_is_used(tmp_path, fake):
    doc = {**DOC, "sheets": [sheet("Legal", [DOC["sheets"][0]["rows"][0]])]}
    path = write_workbook(doc, tmp_path / "x_report_20261209-091500.xlsx")
    assert run(path, tmp_path) == 0 and fake == []
    (word,) = tmp_path.glob("x_final_contract_*.docx")
    assert "Aggregate liability is capped at 100% of the annual contract value." in [
        p.text for p in Document(word).paragraphs]


def test_untidy_text_is_recognised():
    part = fc.ContractPart("P1", "s", 5, "c", "Plain clause text.", "", 0.9, "", [], "text")
    assert not needs_tidy(part)
    for text, kind in (("a | b", "text"), ("Text in image: Buyer", "text"), ("x: y", "table_row")):
        part.draft_text, part.part = text, kind
        assert needs_tidy(part)


def test_not_a_review_workbook(tmp_path, capsys):
    from openpyxl import Workbook
    other = tmp_path / "other.xlsx"
    Workbook().save(other)
    assert run(other, tmp_path) == 1
    assert "no draft parts found" in capsys.readouterr().err


# ---------- The draft's format is kept: tables stay tables, lists stay lists ----------

HEADER = ["Schedule", "Document", "Purpose"]
SCHEDULES = [["1", "Product description and commercial model",
              "Identifies Products, pricing structure, order process and renewal mechanism."],
             ["2", "Quality and engineering requirements",
              "Sets inspection, release, traceability and change-control obligations."],
             ["6", "Sustainability reporting annex",
              "Defines the environmental, human-rights and supply-chain evidence."]]
KB_ROW = {"table": "kb:7", "header": ["Area", "Indicative commitment"],
          "cells": ["Packaging", "Recycled content of at least 30%."]}


def schedule_row(i, cells, score=0.91):
    heads = ["6 Schedules", "6.1 Schedules"]
    text = "; ".join(f"{h}: {c}" for h, c in zip(HEADER, cells))
    return row(f"P{i}", "Clause 6.1 - Schedules (one row of a table)", heads, text,
               "Schedule 3 sets the service levels.", score, "table_row",
               layout={"kind": "table_row", "table": "d:12", "header": HEADER, "cells": cells})


TABLE_DOC = {"settings": DOC["settings"], "choices": {}, "sheets": [
    sheet("Legal", [
        row("P1", "Clause 6.1 - Schedules", ["6 Schedules", "6.1 Schedules"],
            "The following Schedules form part of this Agreement:", "x", 0.9),
        schedule_row(2, SCHEDULES[0]), schedule_row(3, SCHEDULES[1], score=0.62),
        schedule_row(4, SCHEDULES[2]),
        row("P5", "Clause 6.2 - Order", ["6 Schedules", "6.2 Order of precedence"],
            "In case of conflict:\n• the Agreement prevails;\n• then the Schedules.", "x", 0.88),
        row("P6", "Clause 5.2 - Packaging", ["5 Sustainability", "5.2 Packaging"],
            "Packaging shall be recyclable.", "Recycled content", 0.55,
            passage_layout=KB_ROW)])]}


class RowComparer(FakeComparer):
    """Answers a table row with new cells (or a wrong number of them)."""

    def __init__(self, cells=None):
        super().__init__()
        self.cells, self.contents = cells or ["2", "Quality", "Same."], {}

    def ask(self, system, content, fmt, *, max_tokens=None, purpose="", item=""):
        self.contents[(purpose, item.split()[0])] = content
        if fmt is fc.TableRowText:
            super().ask(system, content, TextScore, purpose=purpose, item=item)  # logs it
            return fc.TableRowText(cells=self.cells), None
        return super().ask(system, content, fmt, purpose=purpose, item=item)


def table_workbook(tmp_path, instructions):
    path = write_workbook(TABLE_DOC, tmp_path / "contract_draft_report_20261209-091500.xlsx")
    wb = load_workbook(path)
    ws = wb["Legal"]
    header = [c.value for c in ws[4]]
    for r in range(5, ws.max_row + 1):
        pid = ws.cell(row=r, column=header.index("Id") + 1).value
        if pid in instructions:
            ws.cell(row=r, column=header.index("Instructions") + 1, value=instructions[pid])
    wb.save(path)
    return path


def test_layout_is_read_back_from_the_workbook(tmp_path):
    parts = read_workbook(table_workbook(tmp_path, {}))
    p2 = next(p for p in parts if p.id == "P2")
    assert p2.table == "d:12" and p2.header == HEADER and p2.layout["cells"] == SCHEDULES[0]
    assert next(p for p in parts if p.id == "P1").table is None
    assert next(p for p in parts if p.id == "P6").passage_layout["header"] == KB_ROW["header"]
    assert not needs_tidy(p2)                              # cells known: nothing to tidy


def test_broken_layout_cell_is_read_as_text():
    assert fc._layout('{"header": ["a", "b"], "cells": ["1"]}') is None
    assert fc._layout("not json") is None and fc._layout(None) is None


def test_table_rows_become_one_word_table_with_their_header(tmp_path):
    cells = ["2", "Quality and engineering requirements",
             "Sets inspection, release and traceability obligations per ISO 9001."]
    comparer = RowComparer(cells)
    instructions = {"P3": "Add ISO 9001.", "P6": "Use the knowledge-base commitment."}
    parts = fc.write_contract(read_workbook(table_workbook(tmp_path, instructions)),
                              comparer, workers=1)
    p2, p3 = parts[1], parts[2]
    assert (p2.how, p2.cells, p2.confidence) == ("kept", SCHEDULES[0], 1.0)  # no AI call
    assert not any(item == "P2" for _, item in comparer.contents)
    assert (p3.how, p3.cells) == ("instructed", cells)
    assert p3.text.startswith("Schedule: 2; Document: Quality")       # for the workbook
    asked = comparer.contents[("write table row", "P3")]
    assert "| Schedule | Document | Purpose |" in asked and "| 2 | Quality and" in asked
    assert "| Schedule | Document | Purpose |" in comparer.contents[("score clause", "P3")]

    word = fc.write_word(parts, tmp_path / "c.docx", title="Final contract", source="t")
    doc = Document(word)
    (table,) = doc.tables
    grid = [[c.text for c in r.cells] for r in table.rows]
    assert grid == [HEADER, SCHEDULES[0], cells, SCHEDULES[2]]          # the draft's table
    assert table.rows[0].cells[0].paragraphs[0].runs[0].bold
    texts = [p.text for p in doc.paragraphs]
    assert texts.count("6.1 Schedules") == 1
    assert not any("|" in t or "Schedule: 1" in t for t in texts)       # no pipes, no H: v


def test_lists_stay_lists_and_knowledge_base_rows_are_shown_as_tables(tmp_path):
    comparer = RowComparer()
    parts = fc.write_contract(read_workbook(table_workbook(
        tmp_path, {"P3": "x", "P6": "Use the knowledge-base commitment."})), comparer, workers=1)
    asked = comparer.contents[("write clause", "P6")]
    assert "one row of a table in the knowledge base" in asked
    assert "| Area | Indicative commitment |" in asked
    doc = Document(fc.write_word(parts, tmp_path / "c.docx", title="T", source="t"))
    paras = [(p.style.name, p.text) for p in doc.paragraphs]
    assert ("Normal", "In case of conflict:") in paras
    assert ("List Bullet", "the Agreement prevails;") in paras
    assert ("List Bullet", "then the Schedules.") in paras


def test_wrong_number_of_cells_fails_and_keeps_the_draft_row(tmp_path):
    comparer = RowComparer(["only one cell"])
    parts = fc.write_contract(read_workbook(table_workbook(tmp_path, {"P3": "x", "P6": "y"})),
                              comparer, workers=1)
    p3 = parts[2]
    assert p3.how == "failed" and "3 columns (tried 2 times)" in p3.reason
    doc = Document(fc.write_word(parts, tmp_path / "c.docx", title="T", source="t"))
    row3 = [c.text for c in doc.tables[0].rows[2].cells]
    assert row3 == SCHEDULES[1]                              # the draft row, no note


# ---------- The template: fixed sections 1 and 6 from the draft store ----------

def _stored_review(tmp_path, review_id, *, lose=()):
    """The draft store as the review leaves it: the workbook's parts (P) and the fixed
    template sections (F), each at its place in the draft."""
    from contract_review.pipeline.draft_store import (
        DraftPart,
        DraftStore,
        DraftStoreConfig,
        ReviewInfo,
    )
    config = DraftStoreConfig(path=tmp_path / "drafts")
    head = ["1 Front Matter and Interpretive Principles"]
    six = ["6 Schedules, Signatures and Public Drafting Basis", "6.2 Execution"]
    schedules = ["6 Schedules, Signatures and Public Drafting Basis", "6.1 Schedules"]
    fixed = [DraftPart("F1", "f1", "Clause 1", "1", "fixed", head, "text",
                       "This Agreement follows the Vestas template.", position=0),
             DraftPart("F2", "f2", "Clause 6.1", "6.1", "fixed", schedules, "table_row",
                       "Schedule: 1; Document: Product description",
                       {"kind": "table_row", "table": "d:9", "header": ["Schedule", "Document"],
                        "cells": ["1", "Product description"]}, position=90),
             DraftPart("F3", "f3", "Clause 6.2", "6.2", "fixed", six, "text",
                       "Signed for and on behalf of the parties.", position=91)]
    reviewed = [DraftPart(f"P{i}", f"p{i}", "c", "k", "legal", [], "text", "x",
                          position=10 + i) for i in range(1, 6) if f"P{i}" not in lose]
    info = ReviewInfo(review_id=review_id, draft_file="contract_draft.pdf", draft_sha256="0",
                      report_file="r.xlsx", created="2026-12-13T08:00:00",
                      embedding_model="m", dimension=2)
    with DraftStore(config, model_name="m", dimension=2) as store:
        store.save_review(info, [_with_vector(p) for p in [*fixed, *reviewed]])
    return config


def _with_vector(p):
    p.vector = [1.0, 0.0]
    return p


def with_store(tmp_path, monkeypatch):
    env = tmp_path / "test.env"
    env.write_text(f"LLM_MODEL=gpt-6.2-astra\nDRAFT_STORE_PATH={tmp_path / 'drafts'}\n")
    for var in ("DRAFT_STORE_ENABLED", "DRAFT_STORE_PATH", "DRAFT_COLLECTION"):
        os.environ.pop(var, None)
    return env


def test_fixed_sections_come_from_the_draft_store_in_the_drafts_order(tmp_path, fake,
                                                                       monkeypatch):
    path = workbook(tmp_path, ALL)
    _stored_review(tmp_path, "contract_draft_20261209-091500")      # from the file name
    with_store(tmp_path, monkeypatch)
    assert run(path, tmp_path) == 0
    (word,) = tmp_path.glob("contract_draft_final_contract_*.docx")
    doc = Document(word)
    texts = [p.text for p in doc.paragraphs]
    first = texts.index("1 Front Matter and Interpretive Principles")
    assert first < texts.index("2 Legal Terms")                      # section 1 first
    assert texts.index("This Agreement follows the Vestas template.") == first + 1
    assert texts.index("6.2 Execution") > texts.index("4 Service Terms")     # 6 last
    assert texts[-1] == "Signed for and on behalf of the parties."
    grids = [[[c.text for c in r.cells] for r in t.rows] for t in doc.tables]
    assert [["Schedule", "Document"], ["1", "Product description"]] in grids
    from openpyxl import load_workbook
    wb = load_workbook(path)                                          # 1 and 6 not in it
    assert not any("Vestas template" in str(c.value or "") for ws in wb.worksheets
                   for row in ws.iter_rows() for c in row)


def test_review_id_stored_in_the_workbook_wins_over_the_file_name(tmp_path):
    from contract_review.retrieval.excel_report import write_workbook
    doc = {**DOC, "review_id": "contract_draft_20261213-070000"}
    path = write_workbook(doc, tmp_path / "renamed.xlsx")
    assert fc.review_id_of(path) == "contract_draft_20261213-070000"
    plain = write_workbook(DOC, tmp_path / "contract_draft_report_20261209-091500.xlsx")
    assert fc.review_id_of(plain) == "contract_draft_20261209-091500"
    assert fc.review_id_of(write_workbook(DOC, tmp_path / "x.xlsx")) is None


def test_a_deleted_workbook_row_stops_the_run(tmp_path, fake, monkeypatch, capsys):
    path = workbook(tmp_path, ALL)
    from openpyxl import load_workbook
    wb = load_workbook(path)
    ws = wb["Legal"]
    header = [c.value for c in ws[4]]
    for r in range(ws.max_row, 4, -1):
        if ws.cell(row=r, column=header.index("Id") + 1).value == "P1":
            ws.delete_rows(r)
    wb.save(path)
    _stored_review(tmp_path, "contract_draft_20261209-091500")
    with_store(tmp_path, monkeypatch)
    assert run(path, tmp_path) == 1
    err = capsys.readouterr().err
    assert "Not started: 1 part(s) of the draft are missing from the workbook" in err
    assert "P1" in err and not fake                                   # no AI started


def test_unknown_review_stops_the_run(tmp_path, fake, monkeypatch, capsys):
    path = workbook(tmp_path, ALL)
    _stored_review(tmp_path, "another_review")
    with_store(tmp_path, monkeypatch)
    assert run(path, tmp_path) == 1
    assert "no review 'contract_draft_20261209-091500'" in capsys.readouterr().err
    assert run(path, tmp_path, "--review-id", "another_review") == 0


def test_the_ai_is_told_to_keep_the_numbering():
    assert "Keep the draft's numbering exactly" in fc.WRITE_SYSTEM
    assert "never changed" in fc.TIDY_SYSTEM


# ---------- Smaller models for the simple tasks; cut-off answers ----------

class Named(FakeComparer):
    def __init__(self, model):
        super().__init__()
        self.config = SimpleNamespace(model=model, workers=2, max_tokens=8000)


def test_tidy_and_score_go_to_their_own_models(tmp_path):
    writer, small = Named("gpt-6.2-astra"), Named("gpt-6.2-sol")
    parts = fc.write_contract(read_workbook(workbook(tmp_path, ALL)), writer, workers=1,
                              tidy=small, scorer=small)
    purposes = {"writer": sorted({p for p, _ in writer.asked}),
                "small": sorted({p for p, _ in small.asked})}
    assert purposes == {"writer": ["write clause"],
                        "small": ["score clause", "tidy clause"]}
    assert {p.how for p in parts} >= {"instructed", "tidied", "kept"}


def test_a_cut_off_write_is_not_asked_a_third_time(tmp_path):
    class CutOff(FakeComparer):
        def ask(self, system, content, fmt, **kw):
            self.asked.append((kw.get("purpose"), kw.get("item")))
            if fmt is ContractText and "two hours" in content:
                return None, "the answer was cut off: its reasoning and answer reached the limit"
            return super().ask(system, content, fmt, **kw)
    comparer = CutOff()
    parts = fc.write_contract(read_workbook(workbook(tmp_path, ALL)), comparer, workers=1)
    p2 = next(p for p in parts if p.id == "P2")
    assert p2.how == "failed" and p2.reason.endswith(
        "also with low reasoning effort. The draft text is used.")
    assert sum(item.startswith("P2") for _, item in comparer.asked) == 1   # ask() retried


def test_command_line_uses_a_model_per_task(tmp_path, monkeypatch, capsys):
    from contract_review.retrieval import compare as compare_module
    made = {}

    def factory(config=None, **kw):
        made[config.model] = Named(config.model)
        made[config.model].config = config
        return made[config.model]
    monkeypatch.setattr(compare_module, "ClauseComparer", factory)
    env = tmp_path / "test.env"
    env.write_text("LLM_MODEL=gpt-6.2-astra\nLLM_TIDY_MODEL=gpt-6.2-sol\n"
                   "LLM_SCORE_MODEL=gpt-6.2-sol\n")
    for var in ("LLM_TIDY_MODEL", "LLM_SCORE_MODEL"):
        os.environ.pop(var, None)
    path = workbook(tmp_path, ALL)
    assert fc.main([str(path), "--env-file", str(env), "--out-dir", str(tmp_path)]) == 0
    assert sorted(made) == ["gpt-6.2-astra", "gpt-6.2-sol"]              # one client each
    out = capsys.readouterr().out
    assert "instructions: gpt-6.2-astra, tidying: gpt-6.2-sol, scoring: gpt-6.2-sol" in out
    (usage,) = tmp_path.glob("*_contract_usage_*.csv")
    rows = list(csv.DictReader(usage.open(encoding="utf-8-sig")))
    assert {r["model"] for r in rows[:-1]} == {"gpt-6.2-astra", "gpt-6.2-sol"}
