"""retrieval/review.py: the review command and its three outputs (text, markdown, JSON).

Real Qdrant (local mode, temporary folder) and a fake bag-of-words embedding model; the
command-line test replaces the draft parser, so no unstructured or model download is needed.
"""
import json
import re
import zlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from contract_review.agents.master_agent import MasterAgent as Retriever  # noqa: E402
from contract_review.common.models import (  # noqa: E402
    DocType,
    ElementType,
    ParsedDocument,
    ParsedElement,
    Section,
    SourceInfo,
    TableData,
)
from contract_review.pipeline.chunk import chunk  # noqa: E402
from contract_review.pipeline.embed import EmbedConfig, Embedder  # noqa: E402
from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig  # noqa: E402
from contract_review.retrieval.review import Bands, main, output_paths  # noqa: E402

DIM = 64


class BagOfWords:
    max_seq_length, tokenizer = 512, None

    def get_sentence_embedding_dimension(self):
        return DIM

    def encode(self, texts, **kw):
        out = []
        for t in texts:
            v = np.zeros(DIM)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[zlib.crc32(w.encode()) % DIM] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)


LEGAL = ["2 Legal Terms", "2.3 Liability"]
SERVICE = ["4 Service Terms", "4.2 Service Levels"]


def doc(doc_id, doc_type, elements, *, page=3):
    els = [ParsedElement(text=t, element_type=kind, clause_id=path[-1].split()[0],
                         heading_path=path, order=i, table=table, page_number=page)
           for i, (t, path, kind, table) in enumerate(elements)]
    return ParsedDocument(doc_id=doc_id, source_file=f"{doc_id}.pdf", parser="fake",
                          source=SourceInfo(doc_type=doc_type), elements=els)


KB = [
    doc("Service terms/service_terms", DocType.TECHNICAL_DOC, [
        ("The Supplier shall respond to P1 incidents within one hour.", SERVICE,
         ElementType.TEXT, None)], page=4),
    doc("Legal documentation/handbook", DocType.TECHNICAL_DOC, [
        ("Liability is capped at the annual contract value.", LEGAL, ElementType.TEXT, None)]),
]
SLA = TableData(header=["Severity", "Initial response"], rows=[["P1", "two hours"]])
DRAFT = doc("contract_draft", DocType.CONTRACT_DRAFT, [
    ("Supplier liability is capped at the annual contract value.", LEGAL, ElementType.TEXT,
     None),
    ("The Supplier shall respond to P1 incidents within two hours.", SERVICE,
     ElementType.TEXT, None),
    (SLA.to_markdown(), SERVICE, ElementType.TABLE, SLA),
    ("Packaging must be free of PVC | and 100% recyclable.", ["5 Sustainability Terms",
     "5.2 Packaging"], ElementType.TEXT, None),
])


def fill(store_path):
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    with VectorStore(VectorStoreConfig(path=store_path), model_name=embedder.model_name,
                     dimension=DIM) as store:
        for d in KB:
            store.replace_documents(embedder.embed_chunks(chunk(d, run_id="i")))


@pytest.fixture
def review(tmp_path):
    fill(tmp_path / "q")
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    with VectorStore(VectorStoreConfig(path=tmp_path / "q"), model_name=embedder.model_name,
                     dimension=DIM) as store:
        yield Retriever(store, embedder).review_document(DRAFT)


# ---------- Score bands: numbers -> words ----------

@pytest.mark.parametrize(("score", "label", "verdict"), [
    (0.97, "Very close match", "Well supported"),
    (0.85, "Very close match", "Well supported"),
    (0.75, "Close match", "Well supported - check the details"),
    (0.65, "Partial match", "Partly supported"),
    (0.40, "No real match", "Not supported by the knowledge base"),
    (None, "No real match", "Not supported by the knowledge base"),
])
def test_scores_become_words(score, label, verdict):
    band = Bands().band(score)
    assert (band.match, band.verdict) == (label, verdict)


def test_band_limits_must_rise():
    with pytest.raises(ValueError, match="must rise"):
        Bands(strong=0.7, close=0.8, weak=0.6)


@pytest.fixture
def clean_env(monkeypatch):
    import os
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in ("REVIEW_WEAK_SCORE", "REVIEW_CLOSE_SCORE", "REVIEW_STRONG_SCORE",
                "REPORT_FORMAT"):
        os.environ.pop(var, None)


def test_band_limits_from_env(clean_env, tmp_path):
    f = tmp_path / ".env"
    assert Bands.from_env(f) == Bands()
    f.write_text("REVIEW_WEAK_SCORE=0.5\nREVIEW_CLOSE_SCORE=0.65\nREVIEW_STRONG_SCORE=0.8\n")
    assert Bands.from_env(f) == Bands(strong=0.8, close=0.65, weak=0.5)


def test_bad_band_setting_refused(clean_env, tmp_path):
    f = tmp_path / ".env"
    f.write_text("REVIEW_WEAK_SCORE=high\n")
    with pytest.raises(ValueError, match="REVIEW_WEAK_SCORE must be a number"):
        Bands.from_env(f)


# ---------- Sections ----------

def test_one_clause_one_section(review):
    """All parts of a clause (text and table rows) are filed together."""
    service = [m for m in review.matches if m.draft.metadata.clause_id == "4.2"]
    assert len(service) == 2 and {m.draft.metadata.section for m in service} == {Section.SERVICE}
    assert {m.draft.metadata.classification_method.value for m in review.matches} == {
        "semantic_similarity"}


# ---------- The report document (JSON) ----------

def _doc(review, **kw):
    from contract_review.retrieval.report_document import build_report
    return build_report(review, **kw)


def _sheet(doc, name):
    return next(s for s in doc["sheets"] if s["name"] == name)


def test_document_has_the_five_sheets_and_the_choices(review):
    doc = _doc(review)
    assert doc["schema"] == "contract-review/report-1"
    assert [s["name"] for s in doc["sheets"]] == ["Legal", "Manufacturing", "Service",
                                                  "Sustainability", "No close match"]
    assert doc["choices"]["use"] == [{"value": "knowledge_base", "label": "Knowledge base"},
                                     {"value": "draft_contract", "label": "Draft contract"}]
    assert [c["value"] for c in doc["choices"]["section"]] == [
        "legal", "manufacturing", "service", "sustainability"]
    assert doc["ai"] is None and doc["summary"] is None
    assert doc["settings"]["close_match_limit"] == 0.70
    json.dumps(doc)                                          # plain JSON all the way


def test_team_row_has_passage_score_source_and_reviewer_fields(review):
    row = next(r for r in _sheet(_doc(review), "Service")["rows"]
               if "P1 incidents" in r["draft_text"])
    assert row["id"].startswith("P") and row["clause"] == "Clause 4.2 - Service Levels"
    assert row["filed_under"]["section"] == "service" and row["filed_under"]["confidence"] >= 0.6
    (best,) = row["matches"]
    assert best["section"] == "service" and best["score"] >= 0.70
    assert best["band"] in ("very_close", "close")
    assert best["source"]["label"].startswith("Service terms/service_terms.pdf, page 4")
    assert (best["source"]["file"], best["source"]["page"]) == (
        "Service terms/service_terms.pdf", 4)
    assert row["reviewer"] == {"use": None, "section": None, "notes": ""}
    assert row["ai"] is None and row["ai_suggestion"] is None


def test_columns_describe_the_sheet_for_any_viewer(review):
    sheet = _sheet(_doc(review), "Service")
    cols = {c["label"]: c for c in sheet["columns"]}
    assert cols["Similarity score"] == {"key": "matches.0.score", "label": "Similarity score",
                                        "type": "score", "width": 11}
    assert cols["Final contract should use"]["type"] == "input_choice"
    assert cols["Final contract should use"]["choices"] == "use"
    assert cols["Reviewer notes"]["type"] == "input_text"
    assert "Section in final contract" not in cols


def test_parts_below_the_limit_go_to_no_close_match_with_two_teams(review):
    doc = _doc(review)
    sheet = _sheet(doc, "No close match")
    pvc = next(r for r in sheet["rows"] if "PVC" in r["draft_text"])
    assert pvc["filed_under"]["section"] == "general"
    assert pvc["why_here"].startswith("No team reached 0.60 confidence")
    assert {m["section"] for m in pvc["matches"]} == {"legal", "service"}
    assert pvc["matches"][0]["score"] >= pvc["matches"][1]["score"]
    labels = [c["label"] for c in sheet["columns"]]
    assert labels[-3:] == ["Section in final contract", "Final contract should use",
                           "Reviewer notes"]


def test_every_part_once_with_ids_in_draft_order(review):
    doc = _doc(review)
    rows = [r for s in doc["sheets"] for r in s["rows"]]
    assert len(rows) == len(review.matches)
    assert sorted(r["id"] for r in rows) == sorted(f"P{i}" for i in
                                                  range(1, len(review.matches) + 1))


def test_ai_results_go_into_the_rows(review):
    from contract_review.retrieval.compare import Assessment, Difference
    from contract_review.retrieval.report import PartAdvice
    m = next(m for m in review.matches if "P1 incidents" in m.draft.text)
    cid = m.draft.metadata.chunk_id
    a = {cid: Assessment("deviates", "Two hours instead of one.", differences=[Difference(
        topic="P1 response", draft_says="two hours", knowledge_base_says="one hour",
        passage=1)])}
    advice = {cid: PartAdvice(part_id="P2", use="knowledge_base", section="service",
                              reason="The terms require one hour.")}
    doc = _doc(review, assessments=a, advice=advice, ai_info={"calls": 2})
    sheet = _sheet(doc, "Service")
    row = next(r for r in sheet["rows"] if r["chunk_id"] == cid)
    assert row["ai"]["verdict"] == "deviates" and row["ai"]["verdict_label"] == "Deviates"
    assert row["ai"]["explanation"].startswith("Two hours instead of one.\n- P1 response")
    assert row["ai"]["differences"][0]["knowledge_base_says"] == "one hour"
    assert row["ai_suggestion"] == {"use": "knowledge_base", "section": "service",
                                    "reason": "The terms require one hour."}
    assert row["reviewer"]["use"] is None                        # left to the reviewer
    labels = [c["label"] for c in sheet["columns"]]
    assert labels[-6:] == ["AI verdict", "AI explanation", "AI suggests: use", "AI reason",
                           "Final contract should use", "Reviewer notes"]
    assert doc["ai"] == {"calls": 2}


def test_one_team_only(review):
    doc = _doc(review, only=Section.LEGAL)
    assert _sheet(doc, "Legal")["rows"] and not _sheet(doc, "Service")["rows"]


# ---------- Excel, converted from the document ----------

def _workbook(review, tmp_path, **kw):
    from openpyxl import load_workbook

    from contract_review.retrieval.excel_report import write_workbook
    return load_workbook(write_workbook(_doc(review, **kw), tmp_path / "r.xlsx"))


def _rows(ws):
    header = [c.value for c in ws[4]]
    return header, [dict(zip(header, [c.value for c in row], strict=True))
                    for row in ws.iter_rows(min_row=5)
                    if row[0].value and row[0].value != "No draft parts on this sheet."]


def test_workbook_follows_the_document(review, tmp_path):
    wb = _workbook(review, tmp_path)
    assert wb.sheetnames == ["Legal", "Manufacturing", "Service", "Sustainability",
                             "No close match"]
    header, rows = _rows(wb["Service"])
    assert header == ["Id", "Clause", "Part", "Draft text", "Section confidence",
                      "Closest knowledge-base passage", "Source", "Similarity score", "Match",
                      "Final contract should use", "Reviewer notes"]
    first = next(r for r in rows if "P1 incidents" in r["Draft text"])
    assert first["Source"].startswith("Service terms/service_terms.pdf, page 4")
    assert first["Similarity score"] >= 0.70 and first["Match"] in ("Very close match",
                                                                    "Close match")
    ws = wb["Service"]
    assert [dv.formula1 for dv in ws.data_validations.dataValidation] == [
        '"Knowledge base,Draft contract"']
    assert ws.cell(row=5, column=8).number_format == "0.00"
    assert ws["A2"].value.startswith("Yellow columns are for the reviewer")


def test_no_close_match_sheet_in_excel(review, tmp_path):
    wb = _workbook(review, tmp_path)
    _, rows = _rows(wb["No close match"])
    pvc = next(r for r in rows if "PVC" in r["Draft text"])
    assert {pvc["Best section"], pvc["2nd section"]} == {"Legal", "Service"}
    choices = {dv.formula1 for dv in wb["No close match"].data_validations.dataValidation}
    assert choices == {'"Legal,Manufacturing,Service,Sustainability"',
                       '"Knowledge base,Draft contract"'}
    assert sum(len(_rows(wb[s])[1]) for s in wb.sheetnames) == len(review.matches)
    assert wb["Manufacturing"]["A5"].value == "No draft parts on this sheet."


def test_choice_values_show_as_labels_in_excel(review, tmp_path):
    from openpyxl import load_workbook

    from contract_review.retrieval.excel_report import write_workbook
    doc = _doc(review)
    row = _sheet(doc, "Service")["rows"][0]
    row["reviewer"].update(use="draft_contract", notes="Agreed with Legal.")  # as a web page would
    wb = load_workbook(write_workbook(doc, tmp_path / "edited.xlsx"))
    _, rows = _rows(wb["Service"])
    assert (rows[0]["Final contract should use"], rows[0]["Reviewer notes"]) == (
        "Draft contract", "Agreed with Legal.")


# ---------- Output names ----------

def test_output_names_share_a_time_stamp(tmp_path):
    from datetime import datetime
    when = datetime(2026, 11, 30, 14, 21, 45)
    names = {k: p.name for k, p in output_paths(tmp_path / "contract_draft.pdf",
                                                  tmp_path / "reports", when).items()}
    assert names == {"report": "contract_draft_report_20261130-142145.xlsx",
                     "usage": "contract_draft_llm_usage_20261130-142145.csv"}
    as_json = output_paths(tmp_path / "contract_draft.pdf", tmp_path, when, fmt="json")
    assert as_json["report"].name == "contract_draft_report_20261130-142145.json"


# ---------- The command ----------

@pytest.fixture
def cli(tmp_path, monkeypatch, clean_env):
    """Settings file pointing at a filled store; fake model; fake draft parser."""
    import os

    from contract_review.pipeline import embed as embed_module
    from contract_review.pipeline import parse as parse_module

    for var in ("VECTOR_STORE_PATH", "VECTOR_COLLECTION", "RETRIEVE_TOP_K", "EMBED_CACHE_DIR"):
        os.environ.pop(var, None)
    fill(tmp_path / "cli_q")
    monkeypatch.setattr(embed_module.Embedder, "_model", lambda self: BagOfWords())
    seen = {}

    def fake_parse(path, source, *, config=None, root=None):
        seen["source"], seen["root"] = source, root
        return DRAFT
    monkeypatch.setattr(parse_module, "parse", fake_parse)
    settings = tmp_path / "test.env"
    settings.write_text(f"VECTOR_STORE_PATH={tmp_path / 'cli_q'}\nRETRIEVE_TOP_K=2\n")
    draft = tmp_path / "contract_draft.pdf"
    draft.write_bytes(b"%PDF-1.4")
    return draft, settings, seen


def as_json(cli):
    """Settings file with REPORT_FORMAT=json (the setting, not an option)."""
    _, settings, _ = cli
    settings.write_text(settings.read_text() + "REPORT_FORMAT=json\n")


def run_cli(cli, tmp_path, *extra):
    draft, settings, _ = cli
    out_dir = tmp_path / "out"
    code = main([str(draft), "--env-file", str(settings), "--out-dir", str(out_dir), *extra])
    return code, out_dir


def test_excel_by_default_and_nothing_else(cli, tmp_path, capsys):
    code, out_dir = run_cli(cli, tmp_path, "--contract-id", "C-9")
    assert code == 0
    assert [p.name.split("_2")[0] for p in out_dir.iterdir()] == ["contract_draft_report"]
    (xlsx,) = out_dir.glob("contract_draft_report_*.xlsx")
    screen = capsys.readouterr().out
    assert "Service: 2 clauses:" in screen and f"Report (Excel):    {xlsx.resolve()}" in screen
    _, _, seen = cli
    assert seen["root"] is None                                 # draft: nothing saved
    assert (seen["source"].doc_type, seen["source"].contract_id) == (
        DocType.CONTRACT_DRAFT, "C-9")


def test_json_format_writes_only_the_json_report(cli, tmp_path, capsys):
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path)
    (report,) = out_dir.iterdir()
    assert code == 0 and report.name.startswith("contract_draft_report_")
    assert report.suffix == ".json"
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["schema"] == "contract-review/report-1" and len(doc["sheets"]) == 5
    assert f"Report (JSON):     {report.resolve()}" in capsys.readouterr().out


def test_format_comes_only_from_the_settings(cli, tmp_path, capsys):
    _, settings, _ = cli
    settings.write_text(settings.read_text() + "REPORT_FORMAT=pdf\n")
    with pytest.raises(SystemExit):
        run_cli(cli, tmp_path)
    assert "REPORT_FORMAT must be one of excel, json, got 'pdf'" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["x.pdf", "--format", "json"])                 # no such option any more


def test_default_folder_is_reports(cli, tmp_path, monkeypatch):
    draft, settings, _ = cli
    monkeypatch.chdir(tmp_path)
    assert main([str(draft), "--env-file", str(settings)]) == 0
    assert list((tmp_path / "reports").glob("contract_draft_report_*.xlsx"))


def test_options_override_settings(cli, tmp_path):
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path, "--top-k", "1", "--section", "service")
    doc = json.loads(next(out_dir.iterdir()).read_text(encoding="utf-8"))
    rows = [r for s in doc["sheets"] for r in s["rows"]]
    assert rows and all(r["filed_under"]["section"] == "service" for r in rows)


def test_empty_knowledge_base_is_explained(cli, tmp_path, capsys):
    draft, _, _ = cli
    empty = tmp_path / "empty.env"
    empty.write_text(f"VECTOR_STORE_PATH={tmp_path / 'nothing_here'}\n")
    assert main([str(draft), "--env-file", str(empty), "--out-dir", str(tmp_path)]) == 1
    assert "knowledge base is empty" in capsys.readouterr().err


def test_missing_draft(cli):
    _, settings, _ = cli
    with pytest.raises(SystemExit):
        main(["missing.pdf", "--env-file", str(settings)])


# ---------- With --llm ----------

def _fake_comparer(monkeypatch, overview_ok=True):
    from contract_review.retrieval import compare as compare_module
    from contract_review.retrieval.report import Overview, PartAdvice, Priority, TeamSummary
    calls = {"clauses": 0, "overview": 0}

    class FakeComparer:
        def __init__(self, config):
            self.config = config
            self.calls = self.input_tokens = self.output_tokens = 0
            self.call_log = []

        def _log(self, purpose, item, inp, out):
            from datetime import datetime
            self.call_log.append(compare_module.CallRecord(
                datetime.now(), 0.5, self.config.model, purpose, item, "ok", inp, 0, out, 0,
                (inp * 8 + out * 40) / 1e6))

        def assess_all(self, matches):
            calls["clauses"] += len(matches)
            calls.setdefault("clause_model", self.config.model)
            out = {}
            for m in matches:
                self._log("clause comparison", m.draft.text[:40], 1250, 250)
                status = "not_covered" if not m.hits or "PVC" in m.draft.text else "consistent"
                out[m.draft.metadata.chunk_id] = compare_module.Assessment(
                    status, f"{status} summary", model=self.config.model)
            self.calls, self.input_tokens, self.output_tokens = len(matches), 5000, 1000
            return out

        def ask(self, system, content, output_format, max_tokens=None, **kw):
            self._log(kw.get("purpose", ""), kw.get("item", ""), 3000, 800)
            calls["overview"] += 1
            calls["prompt"] = content
            calls.setdefault("overview_model", self.config.model)
            self.calls += 1
            if not overview_ok:
                return None, "Claude declined to answer"
            advice = [PartAdvice(part_id=pid, use="knowledge_base", section="sustainability",
                                 reason=f"Reason for {pid}.")
                      for pid in re.findall(r"- (P\d+) \[", content)]
            return Overview(executive_summary="Mostly consistent; packaging is not covered.",
                            teams=[TeamSummary(team="service", summary="Service is fine.")],
                            priorities=[Priority(clause_id="C1", reason="Check liability.")],
                            advice=advice), None

        @property
        def estimated_cost_usd(self):
            return 0.04
    monkeypatch.setattr(compare_module, "ClauseComparer", FakeComparer)
    return calls


def test_llm_fills_the_ai_fields_and_writes_the_usage_csv(cli, tmp_path, monkeypatch, capsys):
    calls = _fake_comparer(monkeypatch)
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path, "--llm")
    assert code == 0 and (calls["clauses"], calls["overview"]) == (4, 1)
    assert re.findall(r"- (P\d+) \[", calls["prompt"]) == ["P1", "P2", "P3", "P4"]
    names = sorted(p.name.split("_2")[0] + p.suffix for p in out_dir.iterdir())
    assert names == ["contract_draft_llm_usage.csv", "contract_draft_report.json"]
    (report,) = out_dir.glob("*_report_*.json")
    doc = json.loads(report.read_text(encoding="utf-8"))
    rows = [r for s in doc["sheets"] for r in s["rows"]]
    assert {r["ai"]["verdict"] for r in rows} == {"consistent", "not_covered"}
    assert all(r["ai_suggestion"]["use"] == "knowledge_base" for r in rows)
    assert all(r["ai_suggestion"]["reason"] == f"Reason for {r['id']}." for r in rows)
    assert doc["summary"]["executive_summary"] == "Mostly consistent; packaging is not covered."
    assert doc["summary"]["priorities"][0]["reason"] == "Check liability."
    assert doc["ai"]["calls"] == 5 and doc["ai"]["comparison_model"]
    screen = capsys.readouterr().out
    assert "about $0.04" in screen and "Usage per call:" in screen


def test_llm_excel_has_the_ai_columns(cli, tmp_path, monkeypatch):
    from openpyxl import load_workbook
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, "--llm")
    (xlsx,) = out_dir.glob("*_report_*.xlsx")
    wb = load_workbook(xlsx)
    header, rows = _rows(wb["Service"])
    assert header[-6:] == ["AI verdict", "AI explanation", "AI suggests: use", "AI reason",
                           "Final contract should use", "Reviewer notes"]
    assert rows and all(r["AI suggests: use"] == "Knowledge base" for r in rows)
    assert all(r["Final contract should use"] is None for r in rows)
    _, rows = _rows(wb["No close match"])
    pvc = next(r for r in rows if "PVC" in r["Draft text"])
    assert (pvc["AI suggests: section"], pvc["AI verdict"]) == ("Sustainability",
                                                                "Not covered")


def test_report_survives_a_failed_last_call(cli, tmp_path, monkeypatch):
    _fake_comparer(monkeypatch, overview_ok=False)
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path, "--llm")
    doc = json.loads(next(out_dir.glob("*.json")).read_text(encoding="utf-8"))
    rows = [r for s in doc["sheets"] for r in s["rows"]]
    assert code == 0 and doc["summary"]["problem"] == "Claude declined to answer"
    assert all(r["ai"] for r in rows) and not any(r["ai_suggestion"] for r in rows)


def test_cheaper_model_compares_and_the_main_model_suggests(cli, tmp_path, monkeypatch):
    import os
    calls = _fake_comparer(monkeypatch)
    _, settings, _ = cli
    settings.write_text(settings.read_text() + "LLM_MODEL=gpt-6.2-astra\n"
                        "LLM_COMPARE_MODEL=gpt-6.2-sol\n")
    as_json(cli)
    try:
        code, out_dir = run_cli(cli, tmp_path, "--llm")
    finally:
        for var in ("LLM_MODEL", "LLM_COMPARE_MODEL"):
            os.environ.pop(var, None)
    assert code == 0
    assert (calls["clause_model"], calls["overview_model"]) == ("gpt-6.2-sol", "gpt-6.2-astra")
    doc = json.loads(next(out_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert (doc["ai"]["comparison_model"], doc["ai"]["suggestion_model"]) == (
        "gpt-6.2-sol", "gpt-6.2-astra")


def test_usage_csv_lists_every_call(cli, tmp_path, monkeypatch):
    import csv
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, "--llm")
    (usage,) = out_dir.glob("contract_draft_llm_usage_*.csv")
    rows = list(csv.DictReader(usage.open(encoding="utf-8-sig")))
    assert [r["purpose"] for r in rows[:-1]] == ["clause comparison"] * 4 + [
        "overview and suggestions"]
    assert rows[-1]["call"] == "TOTAL" and rows[-1]["total_tokens"] == "9800"


def test_llm_without_key_stops_early(cli, tmp_path, capsys):
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    code, out_dir = run_cli(cli, tmp_path, "--llm")
    assert code == 1 and "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
    _, _, seen = cli
    assert seen == {} and not out_dir.exists()                  # nothing read, nothing written



def test_report_agent_without_a_model(review, tmp_path):
    from contract_review.agents.report_agent import ReportAgent
    agent = ReportAgent()
    doc = agent.document(review)
    assert agent.save(doc, tmp_path / "w.xlsx").exists()
    assert agent.save(doc, tmp_path / "w.json", "json").exists()
    with pytest.raises(ValueError, match="need a model"):
        agent.assess(review, [])
    with pytest.raises(ValueError, match="unknown report format"):
        agent.save(doc, tmp_path / "w.pdf", "pdf")
