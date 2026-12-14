"""agents/negotiation_agent.py: the final contract against the stored draft.

Vectors are written by hand (4 dimensions) so the matching is visible; the LLM is a fake that
answers from the texts. The score follows the case: more changed clauses, lower score;
Service changes weigh most.
"""
import json

import pytest

from contract_review.agents import negotiation_agent as na
from contract_review.agents.negotiation_agent import (
    ClauseVerdict,
    FinalPart,
    NegotiationAgent,
    NegotiationConfig,
)
from contract_review.common.models import Section
from contract_review.pipeline.draft_store import DraftPart, ReviewInfo


def vec(*v):
    return [float(x) for x in v]


def dpart(i, key, text, vector, section="service"):
    heads = key.split(" > ")
    return DraftPart(part_id=f"P{i}", chunk_id=f"c{i}", clause=f"Clause {heads[-1]}",
                     clause_key=key, section=section, headings=heads, element_type="text",
                     text=text, vector=vector)


def fpart(i, key, text, vector):
    return FinalPart(index=i, clause_key=key, headings=key.split(" > "), text=text,
                     vector=vector)


SL = "4 Service > 4.2 Service levels"
LIAB = "8 Legal > 8.1 Liability"
PACK = "5 Sustainability > 5.2 Packaging"

DRAFT = [dpart(1, SL, "P1 incidents are answered within one hour.", vec(1, 0, 0, 0)),
         dpart(2, SL, "P2 incidents are answered within four hours.", vec(1, 0.3, 0, 0)),
         dpart(3, LIAB, "Liability is capped at the contract value.", vec(0, 1, 0, 0),
               "legal"),
         dpart(4, PACK, "Packaging shall be recyclable.", vec(0, 0, 1, 0), "sustainability")]


class FakeComparer:
    """'60 days', 'four hours' -> 'eight hours' etc. are changes; 'within 1 hour' is the same."""

    def __init__(self, fail=False, other_clause=False):
        self.asked, self.fail, self.other_clause = [], fail, other_clause
        self.calls, self.call_log = 0, []

    def ask(self, system, content, fmt, *, max_tokens=None, purpose="", item=""):
        assert fmt is ClauseVerdict and purpose == "negotiation judge"
        self.asked.append(item)
        self.calls += 1
        if self.fail:
            return None, "timeout"
        final = content.split("FINAL (Vestas):\n")[1]
        changed = any(w in final for w in ("eight", "twice", "PVC", "60"))
        return ClauseVerdict(same_clause=not self.other_clause, changed=changed,
                             change="A deadline changed." if changed else "",
                             reason="Compared."), None


def run(final, comparer=None, **cfg):
    agent = NegotiationAgent(comparer or FakeComparer(), NegotiationConfig(workers=1, **cfg))
    return agent, agent.assess(DRAFT, final)


def by_clause(result):
    return {r.clause: r for r in result.clauses}


def same_as_draft():
    return [fpart(i, p.clause_key, p.text, p.vector) for i, p in enumerate(DRAFT)]


# ---------- matching and judging ----------

def test_unchanged_contract_scores_100_without_any_llm_call():
    comparer = FakeComparer()
    _, result = run(same_as_draft(), comparer)
    assert result.score == 100 and comparer.asked == []
    assert {r.verdict for r in result.clauses} == {"unchanged"}
    assert {r.decided_by for r in result.clauses} == {"identical text"}
    assert [r.clause for r in result.clauses] == ["Clause 4.2 Service levels",
                                                  "Clause 8.1 Liability",
                                                  "Clause 5.2 Packaging"]    # draft order


def test_parts_of_one_clause_are_judged_together_by_the_llm():
    final = same_as_draft()
    final[1].text = "P2 incidents are answered within eight hours."     # a manual edit
    comparer = FakeComparer()
    _, result = run(final, comparer)
    sl = by_clause(result)["Clause 4.2 Service levels"]
    assert comparer.asked == ["Clause 4.2 Service levels"]               # one call per clause
    assert (sl.verdict, sl.decided_by, sl.draft_parts) == ("changed", "LLM", ["P1", "P2"])
    assert "eight hours" in sl.final_text and "four hours" in sl.draft_text
    # weights: service 2 + legal 1 + sustainability 1 = 4; service changed -> 1 - 2/4
    assert (result.changed_weight, result.total_weight, result.score) == (2.0, 4.0, 50)


def test_rewording_with_the_same_effect_is_not_a_change():
    final = same_as_draft()
    final[3].text = "Packaging must be recyclable."
    _, result = run(final)
    assert by_clause(result)["Clause 5.2 Packaging"].verdict == "unchanged"
    assert result.score == 100


def test_spaces_capitals_and_punctuation_are_not_a_change():
    final = same_as_draft()
    final[2].text = "LIABILITY is capped at the contract value"
    comparer = FakeComparer()
    _, result = run(final, comparer)
    assert comparer.asked == [] and result.score == 100


def test_matching_is_by_meaning_not_by_heading_or_order():
    final = list(reversed(same_as_draft()))                      # moved around
    for f in final:
        f.headings, f.clause_key = ["Annex"], "Annex"            # and renamed
    final[0].text = "Packaging shall be free of PVC."            # changed
    _, result = run(final)
    pack = by_clause(result)["Clause 5.2 Packaging"]
    assert pack.verdict == "changed" and pack.similarity == pytest.approx(1.0)
    assert sum(r.verdict == "unchanged" for r in result.clauses) == 2


def test_a_new_sentence_joins_the_clause_of_its_heading_mates():
    final = same_as_draft()
    final.insert(2, fpart(9, SL, "Service credits are paid twice a year.", vec(0, 0, 0, 1)))
    _, result = run(final)
    sl = by_clause(result)["Clause 4.2 Service levels"]
    assert sl.verdict == "changed" and "twice a year" in sl.final_text
    assert len(result.clauses) == 3                               # not an added clause


def test_deleted_and_added_clauses_count_as_changes():
    final = [f for f in same_as_draft() if f.clause_key != LIAB]
    final.append(fpart(9, "9 Insurance", "Supplier keeps product liability insurance.",
                       vec(0.1, 0.05, 0, 1)))
    comparer = FakeComparer()
    _, result = run(final, comparer)
    clauses = by_clause(result)
    assert clauses["Clause 8.1 Liability"].verdict == "deleted"
    added = clauses["9 Insurance (new in the final contract)"]
    assert (added.verdict, added.decided_by) == ("added", "no match")
    assert added.section == "general"           # far from every draft part: General
    assert comparer.asked == []                 # nothing to judge


def test_added_clause_takes_the_section_of_the_closest_draft_parts():
    final = same_as_draft() + [fpart(9, "4.3 Spare parts", "Spare parts within 48 hours.",
                                     vec(0.8, 0.2, 0, 0.6))]
    _, result = run(final, match_min=0.95)
    added = by_clause(result)["4.3 Spare parts (new in the final contract)"]
    assert added.section == "service" and added.weight == 2.0


def test_a_clause_rewritten_beyond_recognition_is_paired_not_deleted_and_added():
    final = same_as_draft()
    final[2] = fpart(2, LIAB, "Each party's liability is limited to 60 days of fees.",
                     vec(0.3, 0.8, 0.3, 0.4))                       # cosine ~0.78
    _, result = run(final, match_min=0.9, pair_min=0.6)
    liab = by_clause(result)["Clause 8.1 Liability"]
    assert liab.verdict == "changed" and liab.decided_by == "LLM"
    assert len(result.clauses) == 3


def test_llm_saying_the_pairing_is_wrong_is_flagged_as_change():
    final = same_as_draft()
    final[3].text = "Packaging shall be recyclable within the EU."
    _, result = run(final, FakeComparer(other_clause=True))
    pack = by_clause(result)["Clause 5.2 Packaging"]
    assert pack.verdict == "changed" and pack.reason.startswith("Paired with a different")


def test_failed_llm_call_counts_as_change_and_is_marked():
    final = same_as_draft()
    final[3].text = "Packaging shall be recyclable within the EU."
    _, result = run(final, FakeComparer(fail=True))
    pack = by_clause(result)["Clause 5.2 Packaging"]
    assert (pack.verdict, pack.decided_by) == ("changed", "LLM failed")
    assert "timeout" in pack.reason


def test_failed_rewrite_note_in_word_is_not_contract_text():
    assert na.FAILED_NOTE.sub("", "Text. [AI rewrite failed - draft text used; see the "
                                  "workbook]") == "Text."
    assert na.NOT_CONTRACT.match("Prepared from contract_draft on 2026-12-09.")


# ---------- score and settings ----------

def test_service_changes_weigh_most():
    service = same_as_draft()
    service[0].text = "P1 incidents are answered within eight hours."
    legal = same_as_draft()
    legal[2].text = "Liability is capped at twice the contract value."
    assert run(service)[1].score < run(legal)[1].score
    by_section = run(service)[1].by_section
    assert by_section["service"] == {"clauses": 1, "changed": 1, "weight": 2.0}


def test_weights_and_limits_from_env(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(os, "environ", dict(os.environ))     # load_dotenv writes into it
    for s in Section:
        monkeypatch.delenv(f"NEGOTIATION_WEIGHT_{s.name}", raising=False)
    monkeypatch.delenv("NEGOTIATION_MATCH_MIN", raising=False)
    env = tmp_path / "t.env"
    env.write_text("NEGOTIATION_WEIGHT_SERVICE=3\nNEGOTIATION_MATCH_MIN=0.8\n")
    c = NegotiationConfig.from_env(env)
    assert c.weight("service") == 3.0 and c.weight("legal") == 1.0 and c.match_min == 0.8
    env.write_text("NEGOTIATION_WEIGHT_LEGAL=high\n")
    with pytest.raises(ValueError, match="not a number"):
        NegotiationConfig.from_env(env)
    with pytest.raises(ValueError):
        NegotiationConfig(match_min=0.5, pair_min=0.6)


# ---------- report ----------

REVIEW = ReviewInfo(review_id="contract_draft_20261212-101500", draft_file="contract_draft.pdf",
                    draft_sha256="ab" * 32, report_file="r.xlsx", created="2026-12-12T10:15:00",
                    embedding_model="m", dimension=4)


def test_report_document_and_workbook(tmp_path):
    from openpyxl import load_workbook

    from contract_review.retrieval.excel_report import write_workbook
    final = same_as_draft()
    final[0].text = "P1 incidents are answered within eight hours."
    agent, result = run(final)
    doc = na.build_document(result, review=REVIEW, final_file="final.docx", model="gpt-x",
                            config=agent.config)
    assert doc["schema"] == "contract-review/negotiation-1" and doc["score"]["value"] == 50
    json.dumps(doc)                                               # JSON-safe
    wb = load_workbook(write_workbook(doc, tmp_path / "n.xlsx"))
    assert wb.sheetnames == ["Summary", "Clauses"]
    summary = {r[0]: r[1] for r in wb["Summary"].iter_rows(min_row=5, values_only=True)}
    assert summary["Acceptance score"] == "50 / 100"
    assert summary["Service (weight 2)"] == "1 of 1 clause(s) changed"
    assert wb["Summary"]["A2"].value.startswith("The more clauses")
    header = [c.value for c in wb["Clauses"][4]]
    rows = list(wb["Clauses"].iter_rows(min_row=5, values_only=True))
    first = dict(zip(header, rows[0]))
    assert (first["Verdict"], first["Section"], first["Weight"]) == ("Changed", "Service", 2)
    assert "Match similarity" not in header
    assert "Match similarity" not in wb["Clauses"]["A3"].value


# ---------- command line ----------

def test_pick_review_by_the_final_contracts_name():
    other = ReviewInfo(**{**REVIEW.__dict__, "review_id": "other_1", "draft_file": "other.pdf"})
    assert na._pick_review(na.Path("contract_draft_final_contract_20261212.docx"),
                           [other, REVIEW]) == REVIEW.review_id
    again = ReviewInfo(**{**REVIEW.__dict__, "review_id": "contract_draft_2"})
    with pytest.raises(ValueError, match="--review-id"):
        na._pick_review(na.Path("contract_draft_final_contract_x.docx"), [REVIEW, again])
    with pytest.raises(ValueError, match="empty"):
        na._pick_review(na.Path("x.docx"), [])


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """A draft store with the review, a fake model, a fake LLM, a fake Word parser."""
    import os

    from contract_review.pipeline import embed as embed_module
    from contract_review.pipeline.draft_store import DraftStore, DraftStoreConfig
    from contract_review.retrieval import compare

    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in ("DRAFT_STORE_PATH", "REPORT_FORMAT", "EMBED_MODEL"):
        os.environ.pop(var, None)

    class Model:
        def get_sentence_embedding_dimension(self):
            return 4
    monkeypatch.setattr(embed_module.Embedder, "_model", lambda self: Model())
    with DraftStore(DraftStoreConfig(path=tmp_path / "drafts"),
                    model_name="BAAI/bge-small-en-v1.5", dimension=4) as store:
        store.save_review(ReviewInfo(**{**REVIEW.__dict__,
                                        "embedding_model": "BAAI/bge-small-en-v1.5"}), DRAFT)
    fake = FakeComparer()
    fake.config = type("C", (), {"model": "gpt-x"})()
    fake.input_tokens = fake.output_tokens = 0
    fake.estimated_cost_usd = None
    monkeypatch.setattr(compare, "ClauseComparer", lambda config: fake)
    monkeypatch.setattr(compare.LLMConfig, "from_env", classmethod(lambda cls, env: None))
    final = same_as_draft()
    final[0].text = "P1 incidents are answered within eight hours."
    monkeypatch.setattr(NegotiationAgent, "final_parts",
                        staticmethod(lambda path, embedder, **kw: final))
    env = tmp_path / "t.env"
    env.write_text(f"DRAFT_STORE_PATH={tmp_path / 'drafts'}\n")
    docx = tmp_path / "contract_draft_final_contract_20261212-120000.docx"
    docx.write_bytes(b"PK")
    return docx, env, fake


def test_cli_scores_the_final_contract(cli, tmp_path, capsys):
    docx, env, fake = cli
    out = tmp_path / "out"
    assert na.main([str(docx), "--env-file", str(env), "--out-dir", str(out)]) == 0
    screen = capsys.readouterr().out
    assert "Acceptance score: 50 / 100" in screen
    assert "review contract_draft_20261212-101500" in screen
    (report,) = out.glob("*_negotiation_*.xlsx")
    assert report.name.startswith(docx.stem)
    assert len(list(out.glob("*_negotiation_usage_*.csv"))) == 1 and fake.calls == 1


def test_cli_lists_and_deletes_reviews(cli, capsys):
    _, env, _ = cli
    assert na.main(["--list-reviews", "--env-file", str(env)]) == 0
    assert "contract_draft_20261212-101500" in capsys.readouterr().out
    assert na.main(["--delete-review", REVIEW.review_id, "--env-file", str(env)]) == 0
    assert "Removed 4 part(s)" in capsys.readouterr().out
    assert na.main(["--delete-review", REVIEW.review_id, "--env-file", str(env)]) == 1


def test_cli_unknown_review_is_explained(cli, capsys):
    docx, env, _ = cli
    assert na.main([str(docx), "--review-id", "nope", "--env-file", str(env)]) == 1
    assert "no review 'nope'" in capsys.readouterr().err


def test_final_word_contract_is_parsed_like_the_draft(tmp_path):
    pytest.importorskip("unstructured")
    from docx import Document

    from contract_review.pipeline.embed import EmbeddedChunk
    doc = Document()
    doc.add_heading("Final contract", 0)
    doc.add_paragraph("Prepared from contract_draft on 2026-12-12.")
    doc.add_heading("4 Service", 1)
    doc.add_heading("4.2 Service levels", 2)
    doc.add_paragraph("P1 incidents are answered within one hour.")
    table = doc.add_table(rows=2, cols=2)
    for cell, text in zip(table.rows[0].cells + table.rows[1].cells,
                          ["Severity", "Response", "P1", "1 hour"]):
        cell.text = text
    path = tmp_path / "final.docx"
    doc.save(path)

    class Embedder:
        def embed_chunks(self, chunks):
            return [EmbeddedChunk(chunk=c, vector=[1.0, 0, 0, 0],
                                  embedding_text=c.text) for c in chunks]
    parts = NegotiationAgent.final_parts(path, Embedder())
    texts = [p.text for p in parts]
    assert "P1 incidents are answered within one hour." in texts
    assert "Severity: P1; Response: 1 hour" in texts
    assert not any("Prepared from" in t or t == "Final contract" for t in texts)
    assert parts[0].headings[-1] == "4.2 Service levels"


# ---------- Fixed template sections (1 and 6): listed, not scored ----------

SIGN = "6 Schedules > 6.2 Execution"
WITH_FIXED = [*DRAFT, dpart(9, SIGN, "Signed for and on behalf of the parties.",
                            vec(0, 0, 0.2, 1), "fixed")]


def test_edits_in_fixed_sections_are_listed_not_scored_and_not_sent_to_the_llm():
    final = [fpart(i, p.clause_key, p.text, p.vector) for i, p in enumerate(WITH_FIXED)]
    final[-1].text = "Signed for and on behalf of the parties in Aarhus."
    comparer = FakeComparer()
    agent = NegotiationAgent(comparer, NegotiationConfig(workers=1))
    result = agent.assess(WITH_FIXED, final)
    sign = by_clause(result)["Clause 6.2 Execution"]
    assert (sign.verdict, sign.decided_by, sign.weight) == ("changed", "not scored", 0.0)
    assert result.score == 100 and comparer.asked == []
    assert result.fixed_edits == [sign] and "fixed" not in result.by_section
    doc = na.build_document(result, review=REVIEW, final_file="f.docx", model="m",
                            config=agent.config)
    summary = {r["item"]: r["value"] for r in doc["sheets"][0]["rows"]}
    assert summary["Fixed sections 1 and 6 (not scored)"] == \
        "edited: Clause 6.2 Execution (changed)"
    row = next(r for r in doc["sheets"][1]["rows"] if r["clause"] == "Clause 6.2 Execution")
    assert row["section_name"] == "Fixed section (not scored)"


def test_a_deleted_fixed_section_is_listed_not_scored():
    final = [fpart(i, p.clause_key, p.text, p.vector) for i, p in enumerate(DRAFT)]
    result = NegotiationAgent(FakeComparer(), NegotiationConfig(workers=1)).assess(
        WITH_FIXED, final)
    sign = by_clause(result)["Clause 6.2 Execution"]
    assert (sign.verdict, sign.decided_by) == ("deleted", "not scored")
    assert result.score == 100
