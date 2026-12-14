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
        "clause_number_rule"}                           # filed by the template's heading


@pytest.fixture
def contextual(tmp_path):
    from contract_review.pipeline.template import TemplateConfig
    fill(tmp_path / "q")
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    with VectorStore(VectorStoreConfig(path=tmp_path / "q"), model_name=embedder.model_name,
                     dimension=DIM) as store:
        yield Retriever(store, embedder, template=TemplateConfig(routing="contextual")
                        ).review_document(DRAFT)


def test_contextual_routing_files_by_meaning(contextual):
    assert {m.draft.metadata.classification_method.value for m in contextual.matches} == {
        "semantic_similarity"}
    assert contextual.routing == "contextual"


# ---------- The report document (JSON) ----------

def _doc(review, **kw):
    from contract_review.retrieval.report_document import build_report
    return build_report(review, **kw)


def _sheet(doc, name):
    return next(s for s in doc["sheets"] if s["name"] == name)


def test_document_has_the_four_team_sheets(review):
    doc = _doc(review)
    assert doc["schema"] == "contract-review/report-1"
    assert [s["name"] for s in doc["sheets"]] == ["Legal", "Manufacturing", "Service",
                                                  "Sustainability"]   # no "No close match"
    assert doc["ai"] is None and doc["summary"] is None
    assert doc["settings"]["close_match_limit"] == 0.70
    assert doc["settings"]["instructions_required_below"] == 0.80
    json.dumps(doc)                                          # plain JSON all the way


def test_team_row_has_passage_score_instructions_and_generated_fields(review):
    row = next(r for r in _sheet(_doc(review), "Service")["rows"]
               if "P1 incidents" in r["draft_text"])
    assert row["id"].startswith("P") and row["clause"] == "Clause 4.2.1 - Service Levels"
    assert row["clause_group"] == "Clause 4.2 - Service Levels"       # the whole clause
    assert row["headings"] == ["4 Service Terms", "4.2 Service Levels"]
    assert row["filed_under"]["section"] == "service" and row["filed_under"]["confidence"] >= 0.6
    (best,) = row["matches"]
    assert best["section"] == "service" and best["score"] >= 0.70
    assert best["source"]["label"].startswith("Service terms/service_terms.pdf, page 4")
    assert row["reviewer"] == {"instructions": ""}
    assert row["generated"] == {"text": None, "confidence": None, "reason": None}


def test_every_sheet_has_the_seven_columns_plus_hidden_ids(review):
    for sheet in _doc(review)["sheets"]:
        cols = sheet["columns"]
        assert [c["label"] for c in cols] == [
            "Clause", "Draft text", "Closest knowledge-base passage", "Similarity score",
            "Instructions", "Generated text", "Confidence score", "Id", "Headings", "Part",
            "Section", "Layout", "Passage layout"]
        assert [c["label"] for c in cols if c.get("hidden")] == [
            "Id", "Headings", "Part", "Section", "Layout", "Passage layout"]
        kinds = {c["label"]: c["type"] for c in cols}
        assert (kinds["Instructions"], kinds["Generated text"], kinds["Confidence score"]) == (
            "input_text", "output_text", "output_number")


def test_part_without_support_stays_on_its_team_sheet(review):
    sheet = _sheet(_doc(review), "Sustainability")
    pvc = next(r for r in sheet["rows"] if "PVC" in r["draft_text"])
    assert pvc["filed_under"]["section"] == "sustainability"           # heading 5
    assert pvc["filed_under"]["confidence"] == 1.0
    assert pvc["why_here"] == "Nothing similar in its team's documents."
    assert pvc["matches"] == []                                         # red Instructions


def test_general_part_goes_to_the_team_of_its_closest_passage(contextual):
    doc = _doc(contextual)
    (pvc,) = [r for s in doc["sheets"] for r in s["rows"] if "PVC" in r["draft_text"]]
    (sheet,) = [s["name"] for s in doc["sheets"] if pvc in s["rows"]]
    assert pvc["filed_under"]["section"] == "general"
    assert sheet == pvc["matches"][0]["section_label"]                  # closest passage
    assert pvc["why_here"].startswith("No team reached 0.60 confidence")
    assert f"on the {sheet} sheet" in pvc["why_here"]


def test_every_part_once_with_ids_in_draft_order(review):
    doc = _doc(review)
    rows = [r for s in doc["sheets"] for r in s["rows"]]
    assert len(rows) == len(review.matches)
    assert sorted(r["id"] for r in rows) == sorted(f"P{i}" for i in
                                                  range(1, len(review.matches) + 1))


def test_ai_results_go_into_the_json_rows(review):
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
    row = next(r for r in _sheet(doc, "Service")["rows"] if r["chunk_id"] == cid)
    assert row["ai"]["verdict"] == "deviates"
    assert row["ai"]["differences"][0]["knowledge_base_says"] == "one hour"
    assert row["ai_suggestion"]["use"] == "knowledge_base"
    assert row["reviewer"]["instructions"] == ""                 # left to the reviewer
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
    assert wb.sheetnames == ["Legal", "Manufacturing", "Service", "Sustainability"]
    ws = wb["Service"]
    header, rows = _rows(ws)
    assert header == [
        "Clause", "Draft text", "Closest knowledge-base passage", "Similarity score",
        "Instructions", "Generated text", "Confidence score", "Id", "Headings", "Part",
        "Section", "Layout", "Passage layout"]
    assert [ws.column_dimensions[x].hidden for x in "HIJKLM"] == [True] * 6
    first = next(r for r in rows if "P1 incidents" in r["Draft text"])
    assert first["Similarity score"] >= 0.70 and first["Instructions"] is None
    assert first["Id"].startswith("P") and first["Headings"] == \
        "4 Service Terms > 4.2 Service Levels"
    assert ws.cell(row=5, column=4).number_format == "0.00"
    assert ws["A2"].value.startswith("Instructions (yellow)")
    assert "below 0.80 (red while empty)" in ws["A2"].value


def test_required_instructions_are_highlighted(review, tmp_path):
    wb = _workbook(review, tmp_path)
    ws = wb["Sustainability"]
    _, rows = _rows(ws)
    assert any("PVC" in r["Draft text"] for r in rows)
    (cf,) = list(ws.conditional_formatting)
    assert str(cf.sqref).startswith("E5")                       # the Instructions column
    assert cf.rules[0].formula == ['AND(OR(D5="",D5<0.8),LEN(TRIM(E5))=0)']
    assert sum(len(_rows(wb[s])[1]) for s in wb.sheetnames) == len(review.matches)
    assert wb["Manufacturing"]["A5"].value == "No draft parts on this sheet."


def test_filled_in_document_converts_to_excel(review, tmp_path):
    from openpyxl import load_workbook

    from contract_review.retrieval.excel_report import write_workbook
    doc = _doc(review)
    row = _sheet(doc, "Service")["rows"][0]
    row["reviewer"]["instructions"] = "Change to one hour."        # as a web page would
    row["generated"] = {"text": "Within one hour.", "confidence": 0.93, "reason": "Done."}
    ws = load_workbook(write_workbook(doc, tmp_path / "edited.xlsx"))["Service"]
    _, rows = _rows(ws)
    assert (rows[0]["Instructions"], rows[0]["Generated text"], rows[0]["Confidence score"]) \
        == ("Change to one hour.", "Within one hour.", 0.93)
    assert ws.cell(row=5, column=7).comment.text == "Done."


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

    for var in ("VECTOR_STORE_PATH", "VECTOR_COLLECTION", "RETRIEVE_TOP_K", "EMBED_CACHE_DIR",
                "DRAFT_STORE_PATH", "DRAFT_COLLECTION", "DRAFT_STORE_ENABLED",
                "SECTION_ROUTING", "TEMPLATE_SECTIONS"):
        os.environ.pop(var, None)
    fill(tmp_path / "cli_q")
    monkeypatch.setattr(embed_module.Embedder, "_model", lambda self: BagOfWords())
    seen = {}

    def fake_parse(path, source, *, config=None, root=None):
        seen["source"], seen["root"] = source, root
        return DRAFT
    monkeypatch.setattr(parse_module, "parse", fake_parse)
    settings = tmp_path / "test.env"
    settings.write_text(f"VECTOR_STORE_PATH={tmp_path / 'cli_q'}\nRETRIEVE_TOP_K=2\n"
                        f"DRAFT_STORE_PATH={tmp_path / 'drafts_q'}\n")
    draft = tmp_path / "contract_draft.pdf"
    draft.write_bytes(b"%PDF-1.4")
    return draft, settings, seen


def as_json(cli):
    """Settings file with REPORT_FORMAT=json (the setting, not an option)."""
    _, settings, _ = cli
    settings.write_text(settings.read_text() + "REPORT_FORMAT=json\n")


def run_cli(cli, tmp_path, *extra, ai=False):
    """ai=False adds --nollm (no API calls); ai=True runs the default, with the AI."""
    draft, settings, _ = cli
    out_dir = tmp_path / "out"
    flags = [] if ai else ["--nollm"]
    code = main([str(draft), "--env-file", str(settings), "--out-dir", str(out_dir), *flags,
                 *extra])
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
    assert doc["schema"] == "contract-review/report-1" and len(doc["sheets"]) == 4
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
    assert main([str(draft), "--env-file", str(settings), "--nollm"]) == 0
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
    assert main([str(draft), "--env-file", str(empty), "--out-dir", str(tmp_path),
                 "--nollm"]) == 1
    assert "knowledge base is empty" in capsys.readouterr().err


def _draft_store(tmp_path):
    from contract_review.pipeline.draft_store import DraftStore, DraftStoreConfig
    from contract_review.pipeline.embed import EmbedConfig, Embedder
    return DraftStore.for_embedder(DraftStoreConfig(path=tmp_path / "drafts_q"),
                                   Embedder(EmbedConfig()))


def test_review_keeps_the_draft_vectors_for_the_negotiation_agent(cli, tmp_path, capsys):
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path)
    doc = json.loads(next(out_dir.iterdir()).read_text(encoding="utf-8"))
    assert code == 0 and doc["review_id"].startswith("contract_draft_2")
    rows = {r["id"]: r for s in doc["sheets"] for r in s["rows"]}
    with _draft_store(tmp_path) as store:
        (info,) = store.reviews()
        assert info.review_id == doc["review_id"] and info.draft_file == "contract_draft.pdf"
        assert info.report_file.startswith("contract_draft_report_")
        assert len(info.draft_sha256) == 64
        _, parts = store.load_review(info.review_id)
    assert [p.part_id for p in parts] == list(rows)                 # every part, in order
    for p in parts:
        r = rows[p.part_id]
        assert (p.text, p.section, p.clause) == (r["draft_text"], r["filed_under"]["section"],
                                                 r["clause_group"])
        assert len(p.vector) == store.dimension
    assert f"(review id {doc['review_id']})" in capsys.readouterr().out


def test_fixed_template_sections_are_kept_out_of_the_report_but_stored(cli, tmp_path,
                                                                       monkeypatch, capsys):
    from contract_review.pipeline import parse as parse_module
    framed = doc("contract_draft", DocType.CONTRACT_DRAFT, [
        ("This Agreement follows the Vestas template.", ["1 Front Matter"],
         ElementType.TEXT, None),
        *[(e.text, e.heading_path, e.element_type, e.table) for e in DRAFT.elements],
        ("Signed for and on behalf of the parties.", ["6 Signatures", "6.2 Execution"],
         ElementType.TEXT, None)])
    monkeypatch.setattr(parse_module, "parse", lambda *a, **kw: framed)
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path)
    report = json.loads(next(out_dir.iterdir()).read_text(encoding="utf-8"))
    texts = [r["draft_text"] for s in report["sheets"] for r in s["rows"]]
    assert code == 0 and not any("template" in t or "Signed" in t for t in texts)
    screen = capsys.readouterr().out
    assert "headings 1 and 6 copied into the final contract as they are (2 part(s)" in screen
    with _draft_store(tmp_path) as store:
        _, parts = store.load_review(report["review_id"])
    assert [p.part_id for p in parts if p.fixed] == ["F1", "F2"]
    assert parts[0].part_id == "F1" and parts[-1].part_id == "F2"      # draft order
    assert parts[-1].clause == "Clause 6.2 - Execution"


def test_draft_store_can_be_switched_off(cli, tmp_path):
    _, settings, _ = cli
    settings.write_text(settings.read_text() + "DRAFT_STORE_ENABLED=false\n")
    code, _ = run_cli(cli, tmp_path)
    assert code == 0 and not (tmp_path / "drafts_q").exists()


def test_missing_draft(cli):
    _, settings, _ = cli
    with pytest.raises(SystemExit):
        main(["missing.pdf", "--env-file", str(settings)])


# ---------- With the AI (the default) ----------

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

        def calls_needed(self, matches):
            return len(list(matches))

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
    code, out_dir = run_cli(cli, tmp_path, ai=True)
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


def test_llm_shows_the_ai_explanation_and_suggestion_in_excel(cli, tmp_path, monkeypatch):
    from openpyxl import load_workbook
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, ai=True)
    (xlsx,) = out_dir.glob("*_report_*.xlsx")
    ws = load_workbook(xlsx)["Service"]
    header, rows = _rows(ws)
    assert header[:9] == ["Clause", "Draft text", "Closest knowledge-base passage",
                          "Similarity score", "AI explanation", "AI suggestion",
                          "Instructions", "Generated text",
                          "Confidence score"]                  # read before instructing
    assert "AI verdict" not in header                         # removed: read as a contradiction
    first = rows[0]
    assert first["AI suggestion"].startswith("Use the knowledge-base wording. Reason for P")
    assert "AI explanation and suggestion" in ws["A3"].value
    (rule_range,) = [str(r.sqref) for r in ws.conditional_formatting]
    assert rule_range.startswith("G5")                   # red "required" moved with Instructions


def test_llm_is_the_default_and_the_old_option_is_gone(cli, tmp_path, monkeypatch):
    calls = _fake_comparer(monkeypatch)
    code, _ = run_cli(cli, tmp_path, ai=True)                 # no option: the AI runs
    assert code == 0 and calls["clauses"] == 4
    with pytest.raises(SystemExit):
        run_cli(cli, tmp_path, "--llm", ai=True)


def test_without_llm_there_are_no_ai_columns(cli, tmp_path):
    from openpyxl import load_workbook
    _, out_dir = run_cli(cli, tmp_path)
    header, _ = _rows(load_workbook(next(out_dir.glob("*.xlsx")))["Service"])
    assert not any(h.startswith("AI ") for h in header if h)


def test_suggestion_names_another_team():
    from contract_review.retrieval.report_document import suggestion_text
    assert suggestion_text("draft_contract", "service", "legal", "Fine as it is.") == \
        "Keep the draft wording. Fine as it is. Belongs to Service."
    assert suggestion_text("knowledge_base", "legal", "legal", "Cap differs.") == \
        "Use the knowledge-base wording. Cap differs."


def test_report_survives_a_failed_last_call(cli, tmp_path, monkeypatch):
    _fake_comparer(monkeypatch, overview_ok=False)
    as_json(cli)
    code, out_dir = run_cli(cli, tmp_path, ai=True)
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
        code, out_dir = run_cli(cli, tmp_path, ai=True)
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
    _, out_dir = run_cli(cli, tmp_path, ai=True)
    (usage,) = out_dir.glob("contract_draft_llm_usage_*.csv")
    rows = list(csv.DictReader(usage.open(encoding="utf-8-sig")))
    assert [r["purpose"] for r in rows[:-1]] == ["clause comparison"] * 4 + [
        "overview and suggestions"]
    assert rows[-1]["call"] == "TOTAL" and rows[-1]["total_tokens"] == "9800"


def test_llm_without_key_stops_early(cli, tmp_path, capsys):
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    code, out_dir = run_cli(cli, tmp_path, ai=True)
    err = capsys.readouterr().err
    assert code == 1 and "ANTHROPIC_API_KEY is not set" in err and "--nollm" in err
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


def test_rows_keep_line_breaks_and_table_layout():
    from types import SimpleNamespace

    from contract_review.retrieval.report_document import layout, tidy_text
    assert tidy_text("In case of  conflict:\n\n•  the Agreement\n• then") == \
        "In case of conflict:\n• the Agreement\n• then"
    row = SimpleNamespace(table_key="d:3", table_header=["Schedule", "Document"],
                          table_cells=["1", "Product description"])
    assert layout(row) == {"kind": "table_row", "table": "d:3",
                           "header": ["Schedule", "Document"],
                           "cells": ["1", "Product description"]}
    assert layout(SimpleNamespace(table_key=None, table_header=None, table_cells=None)) is None



def test_parts_of_a_clause_are_numbered_in_the_drafts_order(review):
    doc = _doc(review)
    rows = sorted((r for s in doc["sheets"] for r in s["rows"]), key=lambda r: r["position"])
    by_clause: dict[str, list[str]] = {}
    for r in rows:
        group = r["clause_group"].replace(" (one row of a table)", "")
        by_clause.setdefault(group, []).append(r["clause"])
    service = by_clause["Clause 4.2 - Service Levels"]
    assert len(service) > 1
    assert service == [f"Clause 4.2.{n} - Service Levels" + (" (one row of a table)"
                                                             if "table" in c else "")
                       for n, c in enumerate(service, start=1)]
    singles = [names for names in by_clause.values() if len(names) == 1]
    assert singles and all(names[0].startswith(group) for group, names in by_clause.items()
                           if len(names) == 1)        # a one-part clause keeps its number


def test_part_numbers_do_not_imitate_real_sub_clauses():
    from types import SimpleNamespace

    from contract_review.retrieval.report_document import part_numbers

    def m(i, cid):
        return SimpleNamespace(draft=SimpleNamespace(metadata=SimpleNamespace(
            clause_id=cid, chunk_id=f"c{i}")))
    review = SimpleNamespace(matches=[m(1, "2.1"), m(2, "2.1"), m(3, "2.1.1"), m(4, "3.2"),
                                      m(5, "3.2"), m(6, "4.1")], fixed=[])
    assert part_numbers(review) == {"c1": "2.1 part 1", "c2": "2.1 part 2", "c3": "2.1.1",
                                    "c4": "3.2.1", "c5": "3.2.2", "c6": "4.1"}


def test_when_no_ai_call_reaches_the_model_the_screen_says_why(cli, tmp_path, monkeypatch,
                                                                capsys):
    from contract_review.retrieval import compare as compare_module
    real = compare_module.ClauseComparer

    class Refused:
        """Every request fails before the model answers (bad key, unknown model, proxy)."""
        def __init__(self):
            self.messages = self.responses = self

        def parse(self, **kw):
            raise PermissionError("401 invalid api key")
    monkeypatch.setattr(compare_module, "ClauseComparer",
                        lambda config=None, **kw: real(config, client=Refused()))
    code, out_dir = run_cli(cli, tmp_path, ai=True)
    out, err = capsys.readouterr()
    assert code == 1                                  # report written, but no AI results
    assert "0 call(s), 0 input / 0 output tokens" in out
    assert "NONE reached the model" in err
    assert "x the API call failed (PermissionError: 401 invalid api key)" in err
    assert len(list(out_dir.glob("*_report_*"))) == 1


def test_failure_report_lists_the_reasons():
    from datetime import datetime

    from contract_review.retrieval.compare import CallRecord, failure_report

    def rec(status):
        return CallRecord(datetime.now(), 0.1, "m", "p", "i", status, 0, 0, 0, 0, None)
    assert failure_report([rec("ok"), rec("ok")]) == []
    lines = failure_report([rec("ok"), rec("cut off"), rec("cut off"), rec("timeout")])
    assert lines[0] == "3 of 4 AI call(s) failed:"
    assert lines[1:3] == ["  2 x cut off", "  1 x timeout"]
