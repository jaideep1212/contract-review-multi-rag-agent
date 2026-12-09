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


def row(pid, clause, heads, text, passage, score, part="text"):
    return {"id": pid, "clause": clause, "draft_text": text, "part": part,
            "headings_text": " > ".join(heads),
            "matches": [{"text": passage, "score": score, "band": "close"}] if passage else [],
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
    sheet("Sustainability", []),
    sheet("No close match", [
        row("P4", "Clause 5.2 - Packaging", ["5 Sustainability", "5.2 Packaging"],
            "Packaging must be free of PVC.", "Claims should be supported by evidence.", 0.57),
        row("P5", "Clause 6.2 - Execution", ["6 Execution"],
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
    for var in ("INSTRUCTIONS_REQUIRED_BELOW", "LLM_MODEL"):
        os.environ.pop(var, None)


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
    assert "No close match, row 5: Clause 5.2 - Packaging (0.57)" in err
    assert "No close match, row 6: Clause 6.2 - Execution (no match)" in err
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
    assert ("List Bullet", "TIDY: Severity: P1; Initial response: 1 hour; Target workaround: "
                           "8 hours") in paras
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


def test_a_failed_part_keeps_the_draft_text_and_says_so(tmp_path, monkeypatch):
    from contract_review.retrieval import compare as compare_module
    monkeypatch.setattr(compare_module, "ClauseComparer",
                        lambda config=None, **kw: FakeComparer(fail={"P2"}))
    path = workbook(tmp_path, ALL)
    assert run(path, tmp_path) == 1                                 # finished, but not clean
    (word,) = tmp_path.glob("*.docx")
    texts = [p.text for p in Document(word).paragraphs]
    assert ("The Supplier shall respond to P1 incidents within two hours. [AI rewrite failed - "
            "draft text used; see the workbook]") in texts
    ws = load_workbook(path)["Service"]
    header = [c.value for c in ws[4]]
    c = header.index("Confidence score") + 1
    assert ws.cell(row=5, column=c).value is None
    assert "Not written: the model declined to answer" in ws.cell(row=5, column=c).comment.text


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
