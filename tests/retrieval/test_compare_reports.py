"""retrieval/compare_reports.py: two reports (JSON or Excel) of the same draft, side by side."""
import copy
import json

import pytest

pytest.importorskip("openpyxl")

from contract_review.retrieval.compare_reports import compare, main, read_report  # noqa: E402
from contract_review.retrieval.excel_report import write_workbook  # noqa: E402

COLUMNS = [
    {"key": "id", "label": "Id", "type": "text", "width": 6},
    {"key": "clause", "label": "Clause", "type": "text", "width": 28},
    {"key": "draft_text", "label": "Draft text", "type": "text", "width": 60},
    {"key": "matches.0.score", "label": "Similarity score", "type": "score", "width": 11},
    {"key": "ai.verdict_label", "label": "AI verdict", "type": "text", "width": 14},
    {"key": "ai.explanation", "label": "AI explanation", "type": "text", "width": 50},
    {"key": "ai_suggestion.use", "label": "AI suggests: use", "type": "label",
     "choices": "use", "width": 15},
    {"key": "reviewer.use", "label": "Final contract should use", "type": "input_choice",
     "choices": "use", "width": 18},
    {"key": "reviewer.notes", "label": "Reviewer notes", "type": "input_text", "width": 45}]


def row(pid, clause, text, verdict, label, use):
    return {"id": pid, "clause": clause, "draft_text": text,
            "matches": [{"score": 0.9, "band": "very_close"}],
            "ai": {"verdict": verdict, "verdict_label": label, "explanation": f"{label}."},
            "ai_suggestion": {"use": use, "section": "legal", "reason": "r"},
            "reviewer": {"use": None, "section": None, "notes": ""}}


DOC = {
    "schema": "contract-review/report-1",
    "settings": {"close_match_limit": 0.7},
    "choices": {"use": [{"value": "knowledge_base", "label": "Knowledge base"},
                        {"value": "draft_contract", "label": "Draft contract"}],
                "section": [{"value": "legal", "label": "Legal"}]},
    "ai": {"comparison_model": "gpt-6.2-astra", "calls": 3, "input_tokens": 3000,
           "output_tokens": 600, "estimated_cost_usd": 0.05},
    "sheets": [{"id": "legal", "name": "Legal", "title": "Legal", "columns": COLUMNS, "rows": [
        row("P1", "Clause 2.3 - Liability", "Liability is capped at the annual value.",
            "consistent", "Consistent", "draft_contract"),
        row("P2", "Clause 2.4 - Disputes", "Arbitration in London after escalation.",
            "deviates", "Deviates", "knowledge_base")]},
        {"id": "no_close_match", "name": "No close match", "title": "No close match",
         "columns": COLUMNS, "rows": []}]}


@pytest.fixture
def two(tmp_path):
    a = tmp_path / "a_report.json"
    a.write_text(json.dumps(DOC), encoding="utf-8")
    other = copy.deepcopy(DOC)
    first = other["sheets"][0]["rows"][0]
    first["ai"].update(verdict="deviates", verdict_label="Deviates",
                       explanation="The cap formula is not in the handbook.")
    first["ai_suggestion"]["use"] = "knowledge_base"
    other["ai"]["estimated_cost_usd"] = 0.02
    b = tmp_path / "b_report.json"
    b.write_text(json.dumps(other), encoding="utf-8")
    return a, b


def test_reads_every_part_of_a_json_report(two):
    r = read_report(two[0])
    assert [(p.clause, p.sheet, p.verdict, p.suggestion) for p in r.parts.values()] == [
        ("Clause 2.3 - Liability", "Legal", "Consistent", "Draft contract"),
        ("Clause 2.4 - Disputes", "Legal", "Deviates", "Knowledge base")]
    assert r.usage.endswith("about $0.05")


def test_reads_the_same_parts_from_the_workbook(two, tmp_path):
    xlsx = write_workbook(DOC, tmp_path / "a_report.xlsx")
    from_json, from_xlsx = read_report(two[0]), read_report(xlsx)
    assert list(from_json.parts) == list(from_xlsx.parts)
    assert [(p.verdict, p.suggestion) for p in from_xlsx.parts.values()] == [
        ("Consistent", "Draft contract"), ("Deviates", "Knowledge base")]
    assert from_xlsx.usage == ""                                 # a workbook has no usage


def test_comparison_counts_and_differences(two):
    text = compare(read_report(two[0]), read_report(two[1]))
    rows = {line[:28].strip(): line[28:].split() for line in text.splitlines()
            if line.startswith(("AI: ", "sheet: ", "draft parts"))}
    assert rows["AI: consistent"] == ["1", "0"] and rows["AI: deviates"] == ["1", "2"]
    assert rows["sheet: Legal"] == ["2", "2"]
    assert "Same AI verdict: 1 of 2 parts in both reports (50%)." in text
    part = text[text.index("WHERE THE REPORTS DIFFER"):]
    assert "A: [Legal] Consistent; suggests Draft contract. Consistent." in part
    assert "B: [Legal] Deviates; suggests Knowledge base. The cap formula is not in the" in part
    assert "Disputes" not in part                                   # agreed parts not listed


def test_json_against_excel(two, tmp_path):
    xlsx = write_workbook(DOC, tmp_path / "a_report.xlsx")
    text = compare(read_report(xlsx), read_report(two[1]))
    assert "Same AI verdict: 1 of 2" in text and "A cost: not in this file" in text


def test_identical_reports_say_none(two):
    text = compare(read_report(two[0]), read_report(two[0]))
    assert "Same AI verdict: 2 of 2" in text and "  None." in text


def test_command_saves_the_comparison(two, capsys):
    a, b = two
    assert main([str(a), str(b)]) == 0
    saved = b.with_name("b_report_vs_a_report.txt")
    assert saved.read_text(encoding="utf-8").startswith("=" * 100)
    assert f"Saved: {saved.resolve()}" in capsys.readouterr().out


def test_other_files_are_refused(tmp_path, capsys):
    other = tmp_path / "notes.txt"
    other.write_text("hello", encoding="utf-8")
    assert main([str(other), str(other)]) == 1
    assert "give a report .json or .xlsx file" in capsys.readouterr().err
    bad = tmp_path / "x.json"
    bad.write_text("{}", encoding="utf-8")
    assert main([str(bad), str(bad)]) == 1
    assert "not a report document" in capsys.readouterr().err


def test_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nope.json"), str(tmp_path / "nope.json")])
