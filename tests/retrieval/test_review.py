"""retrieval/review.py: the review command and its three outputs (text, markdown, JSON).

Real Qdrant (local mode, temporary folder) and a fake bag-of-words embedding model; the
command-line test replaces the draft parser, so no unstructured or model download is needed.
"""
import json
import re
import zlib
from pathlib import Path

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
from contract_review.retrieval.review import (  # noqa: E402
    Bands,
    main,
    output_paths,
    render_retrieval,
    to_json,
)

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
    for var in ("REVIEW_WEAK_SCORE", "REVIEW_CLOSE_SCORE", "REVIEW_STRONG_SCORE"):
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


# ---------- Retrieval results file (no AI) ----------

def test_retrieval_file_explains_itself_and_uses_no_ai(review):
    text = render_retrieval(review)
    flat = " ".join(text.split())
    assert text.startswith("=" * 100 + "\nCONTRACT DRAFT REVIEW - RETRIEVAL RESULTS")
    assert "No AI model was used to write it." in flat
    assert "HOW TO READ THIS REPORT" in text
    assert "Very close match (similarity 0.85 or more)" in flat
    assert "It does not mean Vestas already agrees to the clause" in flat
    assert "AI COMPARISON" not in text


def test_retrieval_file_names_the_final_report_when_there_is_one(review):
    text = " ".join(render_retrieval(review, report_file="draft_report_1.txt").split())
    assert "The final report, written from these results, is draft_report_1.txt." in text


def test_every_passage_has_its_meaning_in_words(review):
    flat = " ".join(render_retrieval(review).split())
    assert re.search(r"1\. Very close match \(similarity 0\.9\d\) - covers the same point in "
                     r"very similar words", flat)
    assert "Verdict: WELL SUPPORTED" in flat
    assert "Verdict: NOT SUPPORTED BY THE KNOWLEDGE BASE" in flat


def test_plain_names_instead_of_codes(review):
    text = render_retrieval(review)
    assert "From: Service terms/service_terms.pdf, page 4, clause 4.2 (technical document)" \
        in text
    assert "Clause 4.2 - Service Levels (one row of a table)" in text
    assert "[technical_doc]" not in text and "§" not in text


def test_not_found_parts_are_listed_separately(review):
    text = render_retrieval(review)
    section = text[text.index("NOT FOUND IN THE KNOWLEDGE BASE (no real match)"):
                   text.index("ONLY PARTLY FOUND")]
    assert "- General (team not certain): Clause 5.2 - Packaging: \"Packaging must be free of PVC" \
        in section
    assert "Clause 2.3" not in section                         # that one was found


def test_only_partly_found_parts_are_listed_separately(review):
    text = render_retrieval(review)
    start = text.index("ONLY PARTLY FOUND")
    section = text[start:text.index("\n" + "=" * 100, start)]
    assert "Service: Clause 4.2 - Service Levels (one row of a table)" in section


def test_empty_lists_say_none(review):
    text = render_retrieval(review, bands=Bands(strong=0.3, close=0.2, weak=0.1))
    section = text[text.index("ONLY PARTLY FOUND"):]
    assert section.splitlines()[2] == "  None."


def test_summary_in_sentences(review):
    text = render_retrieval(review)
    assert "General (team not certain): 1 clause: 0 well supported, 0 partly supported, 1 not " \
        "supported." in " ".join(text.split())


def test_teams_in_order_and_full_draft_text(review):
    text = render_retrieval(review)
    positions = [text.index(f"\n{team}\n") for team in ("LEGAL", "SERVICE",
                                                         "GENERAL (TEAM NOT CERTAIN)")]
    assert positions == sorted(positions)
    assert "The draft says:\n    The Supplier shall respond to P1 incidents within two hours." \
        in text


def test_band_limits_change_the_words(review):
    strict = render_retrieval(review, bands=Bands(strong=0.99, close=0.98, weak=0.97))
    assert "Very close match (similarity" not in strict


def test_one_team_only(review):
    text = render_retrieval(review, only=Section.LEGAL)
    assert "\nLEGAL\n" in text and "\nSERVICE\n" not in text


def test_long_passages_are_shortened():
    from contract_review.retrieval.review import _passage
    assert _passage("word " * 200, 50).endswith("…") and len(_passage("word " * 200, 50)) == 50


# ---------- Section of each clause ----------

def test_every_clause_has_its_section_and_confidence(review):
    text = render_retrieval(review)
    part = text[text.index("SECTION OF EACH CLAUSE"):text.index("SUMMARY BY TEAM")]
    assert re.search(r"^- Clause 2\.3 - Liability: Legal \((0\.9\d|1\.00)\)$", part, re.M)
    assert re.search(r"^- Clause 4\.2 - Service Levels: Service \((0\.9\d|1\.00)\)$", part,
                     re.M)
    assert re.search(r"^- Clause 5\.2 - Packaging: General \(0\.\d\d\)\n    Reason: ", part,
                     re.M)
    assert "Votes" not in part


def test_one_clause_one_section(review):
    """All parts of a clause (text and table rows) are filed together."""
    service = [m for m in review.matches if m.draft.metadata.clause_id == "4.2"]
    assert len(service) == 2 and {m.draft.metadata.section for m in service} == {Section.SERVICE}
    assert {m.draft.metadata.classification_method.value for m in review.matches} == {
        "semantic_similarity"}


def test_general_limit_is_shown(review):
    flat = " ".join(render_retrieval(review, general_below=0.75).split())
    assert "Below 0.75 a clause is General" in flat


# ---------- JSON ----------

def test_json(review):
    data = json.loads(to_json(review))
    service = next(t for t in data["teams"] if t["team"] == "service")
    first = service["clauses"][0]
    assert first["verdict"] == "Well supported" and first["ai"] is None
    assert first["matches"][0]["match"] == "Very close match"
    assert first["matches"][0]["source_file"] == "Service terms/service_terms.pdf"
    assert {"team": "general", "clauses": 1, "very_close": 0, "close": 0,
            "partial": 0, "none": 1} in data["summary"]
    packaging = next(d for d in data["sections"] if "Packaging" in d["clause"])
    assert packaging["section"] == "general" and packaging["confidence"] < 0.6
    assert packaging["nothing_close_enough"] > 0.5


# ---------- Output names ----------

def test_output_names_match_and_share_a_time_stamp(tmp_path):
    from datetime import datetime
    paths = output_paths(tmp_path / "contract_draft.pdf", tmp_path / "reports",
                         datetime(2026, 11, 30, 14, 21, 45))
    assert {k: p.name for k, p in paths.items()} == {
        "retrieval": "contract_draft_retrieval_20261130-142145.txt",
        "report": "contract_draft_report_20261130-142145.txt",
        "excel": "contract_draft_report_20261130-142145.xlsx",
        "usage": "contract_draft_llm_usage_20261130-142145.csv",
        "json": "contract_draft_review_20261130-142145.json"}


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


def run_cli(cli, tmp_path, *extra):
    draft, settings, _ = cli
    out_dir = tmp_path / "out"
    code = main([str(draft), "--env-file", str(settings), "--out-dir", str(out_dir), *extra])
    return code, out_dir


def test_without_llm_only_the_retrieval_file_is_written(cli, tmp_path, capsys):
    code, out_dir = run_cli(cli, tmp_path, "--contract-id", "C-9")
    assert code == 0
    (retrieval,) = out_dir.glob("contract_draft_retrieval_*.txt")
    assert not list(out_dir.glob("*_report_*.txt"))
    assert list(out_dir.glob("contract_draft_report_*.xlsx"))      # the workbook, always
    assert "RETRIEVAL RESULTS" in retrieval.read_text(encoding="utf-8")
    screen = capsys.readouterr().out
    assert "Service: 2 clauses:" in screen and f"Retrieval results: {retrieval.resolve()}" in screen
    assert "Final report" not in screen and "HOW TO READ" not in screen
    _, _, seen = cli
    assert seen["root"] is None                                 # draft: nothing saved
    assert (seen["source"].doc_type, seen["source"].contract_id) == (
        DocType.CONTRACT_DRAFT, "C-9")


def test_default_folder_is_reports(cli, tmp_path, monkeypatch):
    draft, settings, _ = cli
    monkeypatch.chdir(tmp_path)
    assert main([str(draft), "--env-file", str(settings)]) == 0
    assert list((tmp_path / "reports").glob("contract_draft_retrieval_*.txt"))


def test_json_and_print(cli, tmp_path, capsys):
    code, out_dir = run_cli(cli, tmp_path, "--json", "--print")
    (j,) = out_dir.glob("contract_draft_review_*.json")
    assert json.loads(j.read_text(encoding="utf-8"))["teams"]
    assert "HOW TO READ THIS REPORT" in capsys.readouterr().out


def test_options_override_settings(cli, tmp_path):
    code, out_dir = run_cli(cli, tmp_path, "--top-k", "1", "--section", "service")
    (retrieval,) = out_dir.glob("*_retrieval_*.txt")
    text = retrieval.read_text(encoding="utf-8")
    assert not re.findall(r"^  2\. ", text, flags=re.M)          # one passage per clause
    assert "\nLEGAL\n" not in text and "\nSERVICE\n" in text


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


# ---------- With --llm: the final report ----------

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


def test_llm_writes_both_files_with_matching_names(cli, tmp_path, monkeypatch, capsys):
    calls = _fake_comparer(monkeypatch)
    code, out_dir = run_cli(cli, tmp_path, "--llm")
    assert code == 0 and (calls["clauses"], calls["overview"]) == (4, 1)
    assert re.findall(r"- (P\d+) \[", calls["prompt"]) == ["P1", "P2", "P3", "P4"]
    (retrieval,) = out_dir.glob("contract_draft_retrieval_*.txt")
    (report,) = out_dir.glob("contract_draft_report_*.txt")
    assert retrieval.name.split("_retrieval_")[1] == report.name.split("_report_")[1]
    retrieval_text = retrieval.read_text(encoding="utf-8")
    report_text = report.read_text(encoding="utf-8")
    assert "AI COMPARISON" not in retrieval_text and "consistent summary" not in retrieval_text
    assert report.name in " ".join(retrieval_text.split())      # points to the report
    assert retrieval.name in " ".join(report_text.split())      # and back
    assert "Mostly consistent; packaging is not covered." in report_text
    screen = capsys.readouterr().out
    assert f"Final report:      {report.resolve()}" in screen and "about $0.04" in screen


def test_cheaper_model_compares_and_the_main_model_summarises(cli, tmp_path, monkeypatch,
                                                              capsys):
    import os
    calls = _fake_comparer(monkeypatch)
    _, settings, _ = cli
    settings.write_text(settings.read_text() + "LLM_MODEL=gpt-6.2-astra\n"
                        "LLM_COMPARE_MODEL=gpt-6.2-sol\n")
    try:
        code, out_dir = run_cli(cli, tmp_path, "--llm")
    finally:
        for var in ("LLM_MODEL", "LLM_COMPARE_MODEL"):
            os.environ.pop(var, None)
    assert code == 0
    assert (calls["clause_model"], calls["overview_model"]) == ("gpt-6.2-sol", "gpt-6.2-astra")
    (report,) = out_dir.glob("*_report_*.txt")
    text = report.read_text(encoding="utf-8")
    assert "Written by: gpt-6.2-astra (summary) and gpt-6.2-sol (clause comparisons)," in text
    assert "sent to the OpenAI API to write it." in " ".join(text.split())
    screen = capsys.readouterr().out
    assert "with gpt-6.2-sol ..." in screen
    assert "gpt-6.2-sol, 4 call(s)" in screen and "gpt-6.2-astra, 1 call(s)" in screen
    assert "about $0.08 in all" in screen


def test_llm_report_lists_what_is_not_found(cli, tmp_path, monkeypatch):
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, "--llm")
    (report,) = out_dir.glob("*_report_*.txt")
    text = report.read_text(encoding="utf-8")
    section = text[text.index("NOT FOUND IN THE KNOWLEDGE BASE"):
                   text.index("SECTION OF EACH CLAUSE")]
    assert "General (team not certain) (1):" in section
    assert "- Clause 5.2 - Packaging: \"Packaging must be free of PVC" in section


def test_llm_report_survives_a_failed_overview(cli, tmp_path, monkeypatch):
    _fake_comparer(monkeypatch, overview_ok=False)
    code, out_dir = run_cli(cli, tmp_path, "--llm")
    (report,) = out_dir.glob("*_report_*.txt")
    text = " ".join(report.read_text(encoding="utf-8").split())
    assert code == 0 and "Not available: Claude declined to answer." in text
    assert "Clause 2.3 - Liability" in text                     # clause results still there


def test_llm_without_key_stops_early(cli, tmp_path, capsys):
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    code, out_dir = run_cli(cli, tmp_path, "--llm")
    assert code == 1 and "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
    _, _, seen = cli
    assert seen == {} and not out_dir.exists()                  # nothing read, nothing written


def test_json_carries_the_ai_result_with_llm(cli, tmp_path, monkeypatch):
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, "--llm", "--json")
    (j,) = out_dir.glob("*.json")
    data = json.loads(j.read_text(encoding="utf-8"))
    statuses = {c["ai"]["status"] for t in data["teams"] for c in t["clauses"]}
    assert statuses == {"consistent", "not_covered"}


# ---------- The Excel workbook ----------

def _workbook(review, tmp_path, **kw):
    from openpyxl import load_workbook

    from contract_review.retrieval.excel_report import write_workbook
    from contract_review.retrieval.review import TEAM_NAMES, _clause_name, _where
    path = write_workbook(review, tmp_path / "r.xlsx", bands=Bands(), team_names=TEAM_NAMES,
                          clause_name=_clause_name, where=_where, **kw)
    return load_workbook(path)


def _rows(ws):
    header = [c.value for c in ws[4]]
    return header, [dict(zip(header, [c.value for c in row], strict=True))
                    for row in ws.iter_rows(min_row=5)
                    if row[0].value and row[0].value != "No draft parts on this sheet."]


def test_workbook_has_the_five_sheets(review, tmp_path):
    wb = _workbook(review, tmp_path)
    assert wb.sheetnames == ["Legal", "Manufacturing", "Service", "Sustainability",
                             "No close match"]


def test_team_sheet_shows_closest_passage_score_and_reviewer_columns(review, tmp_path):
    ws = _workbook(review, tmp_path)["Service"]
    header, rows = _rows(ws)
    assert header == ["Clause", "Part", "Draft text", "Closest knowledge-base passage", "Source",
                      "Similarity score", "Match", "Final contract should use",
                      "Reviewer notes"]
    assert rows and all(r["Similarity score"] >= 0.70 for r in rows)
    first = rows[0]
    assert first["Draft text"].startswith("The Supplier shall respond to P1 incidents")
    assert first["Source"].startswith("Service terms/service_terms.pdf, page 4")
    assert first["Match"] in ("Very close match", "Close match")
    choices = [dv.formula1 for dv in ws.data_validations.dataValidation]
    assert choices == ['"Knowledge base,Draft contract"']
    assert ws.cell(row=5, column=6).number_format == "0.00"
    assert ws["A2"].value.startswith("Yellow columns are for the reviewer")


def test_parts_below_the_limit_go_to_the_no_match_sheet_with_two_teams(review, tmp_path):
    wb = _workbook(review, tmp_path)
    header, rows = _rows(wb["No close match"])
    assert header[-3:] == ["Section in final contract", "Final contract should use",
                           "Reviewer notes"]
    pvc = next(r for r in rows if "PVC" in r["Draft text"])
    assert pvc["Filed under"].startswith("General")
    assert pvc["Why it is here"].startswith("No team reached 0.60 confidence")
    assert {pvc["Best section"], pvc["2nd section"]} == {"Legal", "Service"}
    assert pvc["Best score"] >= pvc["2nd score"]
    every_team_row = [r["Draft text"] for s in ("Legal", "Service")
                      for r in _rows(wb[s])[1]]
    assert pvc["Draft text"] not in every_team_row               # each part once
    choices = {dv.formula1 for dv in wb["No close match"].data_validations.dataValidation}
    assert choices == {'"Legal,Manufacturing,Service,Sustainability"',
                       '"Knowledge base,Draft contract"'}


def test_every_draft_part_appears_once(review, tmp_path):
    wb = _workbook(review, tmp_path)
    n = sum(len(_rows(wb[s])[1]) for s in wb.sheetnames)
    assert n == len(review.matches)


def test_empty_sheet_says_so(review, tmp_path):
    ws = _workbook(review, tmp_path)["Manufacturing"]
    assert ws["A5"].value == "No draft parts on this sheet."


def test_ai_columns_with_llm(review, tmp_path):
    from contract_review.retrieval.compare import Assessment, Difference
    m = next(m for m in review.matches if "P1 incidents" in m.draft.text)
    a = {m.draft.metadata.chunk_id: Assessment(
        "deviates", "Two hours instead of one.", differences=[Difference(
            topic="P1 response", draft_says="two hours", knowledge_base_says="one hour",
            passage=1)])}
    header, rows = _rows(_workbook(review, tmp_path, assessments=a)["Service"])
    assert "AI verdict" in header and "AI explanation" in header
    row = next(r for r in rows if "P1 incidents" in r["Draft text"])
    assert row["AI verdict"] == "Deviates"
    assert row["AI explanation"].startswith("Two hours instead of one.\n- P1 response: the "
                                            "draft says \"two hours\"")


def test_the_report_agent_writes_the_workbook(cli, tmp_path, monkeypatch):
    from contract_review.agents.report_agent import ReportAgent
    calls = []
    original = ReportAgent.write_excel

    def spy(self, review, path, **kw):
        calls.append((self.comparer, Path(path).suffix))
        return original(self, review, path, **kw)
    monkeypatch.setattr(ReportAgent, "write_excel", spy)
    code, _ = run_cli(cli, tmp_path)
    assert code == 0 and calls == [(None, ".xlsx")]              # without --llm: no AI


def test_report_agent_needs_a_model_only_for_the_text(review, tmp_path):
    from contract_review.agents.report_agent import ReportAgent
    from contract_review.retrieval.review import TEAM_NAMES, TEAM_ORDER, _clause_name, _where
    agent = ReportAgent(None, team_names=TEAM_NAMES, team_order=TEAM_ORDER,
                        clause_name=_clause_name, where=_where)
    assert agent.write_excel(review, tmp_path / "w.xlsx").exists()
    with pytest.raises(ValueError, match="needs an AI model"):
        agent.write(review, [])


def test_last_call_fills_the_ai_suggestion_columns(cli, tmp_path, monkeypatch):
    from openpyxl import load_workbook
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, "--llm")
    (xlsx,) = out_dir.glob("*_report_*.xlsx")
    wb = load_workbook(xlsx)
    header, rows = _rows(wb["Service"])
    assert header[-4:] == ["AI suggests: use", "AI reason", "Final contract should use",
                           "Reviewer notes"]
    assert rows and all(r["AI suggests: use"] == "Knowledge base" for r in rows)
    assert all(r["AI reason"].startswith("Reason for P") for r in rows)
    assert all(r["Final contract should use"] is None for r in rows)   # left to the reviewer
    header, rows = _rows(wb["No close match"])
    pvc = next(r for r in rows if "PVC" in r["Draft text"])
    assert (pvc["AI suggests: section"], pvc["AI suggests: use"]) == ("Sustainability",
                                                                      "Knowledge base")


def test_llm_writes_a_csv_of_every_call(cli, tmp_path, monkeypatch, capsys):
    import csv
    _fake_comparer(monkeypatch)
    _, out_dir = run_cli(cli, tmp_path, "--llm")
    (usage,) = out_dir.glob("contract_draft_llm_usage_*.csv")
    rows = list(csv.DictReader(usage.open(encoding="utf-8-sig")))
    assert [r["purpose"] for r in rows[:-1]] == ["clause comparison"] * 4 + [
        "overview and suggestions"]
    assert [r["call"] for r in rows] == ["1", "2", "3", "4", "5", "TOTAL"]
    total = rows[-1]
    assert (total["input_tokens"], total["output_tokens"], total["total_tokens"]) == (
        "8000", "1800", "9800")
    assert total["item"] == "5 call(s)" and total["status"] == "5 ok"
    assert f"Usage per call:    {usage.resolve()}" in capsys.readouterr().out


def test_no_usage_csv_without_llm(cli, tmp_path):
    _, out_dir = run_cli(cli, tmp_path)
    assert not list(out_dir.glob("*_llm_usage_*"))
