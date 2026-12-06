"""retrieval/report.py: the final report written from the clause comparisons.

A fake comparer stands in for Claude, so no API key, network or cost is involved.
"""
from datetime import datetime
from types import SimpleNamespace

from contract_review.common.models import Chunk as ChunkModel
from contract_review.common.models import (
    ClassificationMethod,
    DocType,
    ElementType,
    Section,
)
from contract_review.pipeline.retrieve import ClauseMatches
from contract_review.pipeline.vector_store import SearchHit
from contract_review.retrieval.compare import Assessment, Difference, Quote
from contract_review.retrieval.report import (
    Overview,
    Priority,
    TeamSummary,
    group_clauses,
    render_report,
    write_overview,
)

TEAM_NAMES = {Section.LEGAL: "Legal", Section.SERVICE: "Service",
              Section.SUSTAINABILITY: "Sustainability"}


def chunk(text, section, index, clause, heading, *, draft=True, element=ElementType.TEXT):
    source = "draft.pdf" if draft else f"{section.value}/terms.pdf"
    return ChunkModel.create(
        text, doc_id=source, chunk_index=index, source_file=source,
        doc_type=DocType.CONTRACT_DRAFT if draft else DocType.TECHNICAL_DOC, section=section,
        classification_method=ClassificationMethod.DOCUMENT_MAPPING,
        classification_confidence=1.0, clause_id=clause, heading_path=[heading],
        element_type=element, page_number=1, run_id="r")


KB_P1 = chunk("The Supplier shall respond to P1 incidents within one hour.", Section.SERVICE, 0,
              "4.2", "4.2 Service Levels", draft=False)
LIABILITY = ClauseMatches(chunk("Liability is capped at 100 % of the contract value.",
                                Section.LEGAL, 0, "2.3", "2.3 Liability"), [])
ROW_A = ClauseMatches(chunk("P1 | two hours", Section.SERVICE, 1, "4.2", "4.2 Service Levels",
                            element=ElementType.TABLE_ROW), [SearchHit(KB_P1, 0.9)])
ROW_B = ClauseMatches(chunk("P2 | one day", Section.SERVICE, 2, "4.2", "4.2 Service Levels",
                            element=ElementType.TABLE_ROW), [SearchHit(KB_P1, 0.8)])
PACKAGING = ClauseMatches(chunk("Packaging must be free of PVC.", Section.SUSTAINABILITY, 3,
                                "5.2", "5.2 Packaging"), [])
TEAMS = [(Section.LEGAL, [LIABILITY]), (Section.SERVICE, [ROW_A, ROW_B]),
         (Section.SUSTAINABILITY, [PACKAGING])]


def name(m):
    clause = m.draft.metadata.clause_id
    suffix = " (one row of a table)" if m.draft.metadata.element_type == ElementType.TABLE_ROW \
        else ""
    return f"Clause {clause} - {m.draft.metadata.heading_path[-1][len(clause) + 1:]}{suffix}"


def where(hit):
    return f"{hit.chunk.metadata.source_file}, page 1"


def assessments():
    deviates = Assessment(
        "deviates", "The draft allows two hours; the terms require one.",
        differences=[Difference(topic="P1 response time", draft_says="two hours",
                                knowledge_base_says="one hour", passage=1)],
        evidence=[Quote(passage=1, quote="respond to P1 incidents within one hour")])
    return {LIABILITY.draft.metadata.chunk_id: Assessment("consistent", "Same cap."),
            ROW_A.draft.metadata.chunk_id: deviates,
            ROW_B.draft.metadata.chunk_id: Assessment("consistent", "P2 matches."),
            PACKAGING.draft.metadata.chunk_id: Assessment(
                "not_covered", "No document deals with PVC in packaging.")}


def groups():
    return group_clauses(TEAMS, assessments(), name, list(TEAM_NAMES))


class FakeComparer:
    config = SimpleNamespace(max_tokens=8000)

    def __init__(self, parsed=None, problem=None):
        self.parsed, self.problem, self.seen = parsed, problem, []

    def ask(self, system, content, output_format, max_tokens=None, **kw):
        self.seen.append((system, content, output_format))
        self.max_tokens = max_tokens
        return self.parsed, self.problem


def overview(**kw):
    data = {"executive_summary": "One deviation in service levels; packaging not covered.",
            "teams": [TeamSummary(team="service", summary="Response time is too slow.")],
            "priorities": [Priority(clause_id="C2", reason="P1 response time differs.")]}
    data.update(kw)
    return Overview(**data)


def report(result, **kw):
    review = SimpleNamespace(source_file="draft.pdf")
    return render_report(review, groups(), result, model="claude-opus-5-5",
                         team_names=TEAM_NAMES, where=where, created=datetime(2026, 11, 30),
                         **kw)


# ---------- Grouping ----------

def test_rows_of_one_clause_become_one_group():
    g = groups()
    assert [(x.id, x.name, len(x.parts)) for x in g] == [
        ("C1", "Clause 2.3 - Liability", 1), ("C2", "Clause 4.2 - Service Levels", 2),
        ("C3", "Clause 5.2 - Packaging", 1)]


def test_group_status_is_the_most_important_part():
    assert [x.status for x in groups()] == ["consistent", "deviates", "not_covered"]


def test_clauses_without_an_assessment_are_left_out():
    only = {ROW_A.draft.metadata.chunk_id: assessments()[ROW_A.draft.metadata.chunk_id]}
    assert [x.id for x in group_clauses(TEAMS, only, name, list(TEAM_NAMES))] == ["C1"]


# ---------- The overview call ----------

def test_overview_is_asked_once_with_clause_ids():
    comparer = FakeComparer(overview())
    result = write_overview(comparer, groups())
    (system, content, fmt), = comparer.seen
    assert fmt is Overview and "C2" in content and "C3" in content
    assert result.problem is None and result.notes == []


def test_unknown_and_repeated_priorities_are_removed():
    parsed = overview(priorities=[Priority(clause_id="c2", reason="a"),
                                  Priority(clause_id="C2", reason="again"),
                                  Priority(clause_id="C99", reason="made up")])
    result = write_overview(FakeComparer(parsed), groups())
    assert [p.clause_id for p in result.overview.priorities] == ["C2"]
    assert result.notes == ["priority for unknown clause 'C99' removed"]


def test_long_priority_lists_are_shortened():
    many = [(Section.SERVICE, [ClauseMatches(
        chunk(f"Row {i}", Section.SERVICE, i, f"9.{i}", f"9.{i} Item"), [])
        for i in range(12)])]
    a = {m.draft.metadata.chunk_id: Assessment("deviates", "x") for _, ms in many for m in ms}
    g = group_clauses(many, a, name, list(TEAM_NAMES))
    parsed = overview(priorities=[Priority(clause_id=x.id, reason="r") for x in g])
    result = write_overview(FakeComparer(parsed), g)
    assert len(result.overview.priorities) == 10
    assert "shortened from 12 to 10" in result.notes[0]


def test_teams_not_in_the_draft_are_dropped():
    parsed = overview(teams=[TeamSummary(team="Manufacturing", summary="invented"),
                             TeamSummary(team="Service", summary="ok")])
    result = write_overview(FakeComparer(parsed), groups())
    assert [t.team for t in result.overview.teams] == ["service"]


def test_failed_overview_reports_why():
    result = write_overview(FakeComparer(problem="Claude declined to answer"), groups())
    assert result.overview is None and result.problem == "Claude declined to answer"


def test_no_clauses_means_no_call():
    comparer = FakeComparer(overview())
    assert write_overview(comparer, []).overview is None and comparer.seen == []


# ---------- Suggestions for every part (the last call) ----------

def parts():
    ms = [m for _, ms in TEAMS for m in ms]
    return {m.draft.metadata.chunk_id: (f"P{i}", "sheet: Legal; best match 0.90")
            for i, m in enumerate(ms, start=1)}


def test_last_call_labels_every_part_and_allows_a_longer_answer():
    from contract_review.retrieval.report import PartAdvice
    advice = [PartAdvice(part_id="p1", use="Draft contract", section="Legal", reason="Same."),
              PartAdvice(part_id="P2", use="knowledge_base", section="service", reason="1 h."),
              PartAdvice(part_id="P2", use="draft_contract", section="service", reason="dup"),
              PartAdvice(part_id="P99", use="draft_contract", section="legal", reason="?")]
    comparer = FakeComparer(overview(advice=advice))
    result = write_overview(comparer, groups(), parts())
    (_, content, _), = comparer.seen
    assert "- P1 [sheet: Legal; best match 0.90; draft: \"Liability is capped" in content
    assert comparer.max_tokens == 16000
    by_part = {a.part_id: (a.use, a.section) for a in result.advice.values()}
    assert by_part == {"P1": ("draft_contract", "legal"), "P2": ("knowledge_base", "service")}
    assert "suggestion for unknown part 'P99' removed" in result.notes
    assert "no suggestion for 2 of 4 part(s)" in result.notes


def test_without_parts_the_call_is_unchanged():
    comparer = FakeComparer(overview())
    result = write_overview(comparer, groups())
    assert comparer.max_tokens is None and result.advice == {}
    assert " P1 [" not in comparer.seen[0][1]


# ---------- The report ----------

def test_report_has_its_sections_in_order():
    text = report(write_overview(FakeComparer(overview()), groups()),
                  retrieval_file="draft_retrieval_1.txt", usage_note="5 calls, about $0.04")
    order = ["CONTRACT DRAFT REVIEW - FINAL REPORT", "WHAT THE RESULTS MEAN",
             "EXECUTIVE SUMMARY", "REVIEW FIRST", "NOT FOUND IN THE KNOWLEDGE BASE",
             "SUMMARY BY TEAM", "\nLEGAL\n", "\nSERVICE\n", "\nSUSTAINABILITY\n", "AI usage:"]
    positions = [text.index(s) for s in order]
    assert positions == sorted(positions)
    assert "draft_retrieval_1.txt" in text and "suggestion written by an AI model" in text


def test_not_found_section_lists_uncovered_parts_by_team():
    text = report(write_overview(FakeComparer(overview()), groups()))
    section = text[text.index("NOT FOUND IN THE KNOWLEDGE BASE"):text.index("SUMMARY BY TEAM")]
    assert "Sustainability (1):" in section
    assert '- Clause 5.2 - Packaging: "Packaging must be free of PVC."' in section
    assert "No document deals with PVC in packaging." in section
    assert "Liability" not in section and "Service" not in section


def test_not_found_section_says_none_when_all_is_covered():
    a = assessments()
    a[PACKAGING.draft.metadata.chunk_id] = Assessment("consistent", "Covered.")
    g = group_clauses(TEAMS, a, name, list(TEAM_NAMES))
    text = render_report(SimpleNamespace(source_file="d.pdf"), g,
                         write_overview(FakeComparer(overview()), g), model="m",
                         team_names=TEAM_NAMES, where=where)
    assert "None: every part of the draft is dealt with" in text


def test_priorities_use_names_and_reasons():
    text = report(write_overview(FakeComparer(overview()), groups()))
    first = text[text.index("REVIEW FIRST"):text.index("NOT FOUND")]
    assert "1. Clause 4.2 - Service Levels (Service)" in first
    assert "P1 response time differs." in first


def test_a_clause_appears_once_with_all_its_rows():
    text = report(write_overview(FakeComparer(overview()), groups()))
    service = text[text.index("\nSERVICE\n"):text.index("\nSUSTAINABILITY\n")]
    assert service.count("Clause 4.2 - Service Levels") == 1
    assert 'Table row: "P1 | two hours"' in service and 'Table row: "P2 | one day"' in service
    assert 'the draft says "two hours"; the knowledge base says "one hour" ' \
           "(service/terms.pdf, page 1)" in " ".join(service.split())


def test_failed_overview_falls_back_to_code_lists():
    text = " ".join(report(write_overview(FakeComparer(problem="Claude declined to answer"),
                                          groups())).split())
    assert "Not available: Claude declined to answer. The clause results below are complete." \
        in text
    assert "- Clause 4.2 - Service Levels (Service)" in text        # review-first from code
    assert "Clause 2.3 - Liability" in text


def test_team_counts_in_summary():
    text = report(write_overview(FakeComparer(overview()), groups()))
    assert "Service: 1 clause(s) - 1 deviate." in " ".join(text.split())
    assert "Response time is too slow." in text
