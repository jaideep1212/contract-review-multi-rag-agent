"""retrieval/report.py: the final report written from the clause comparisons.

A fake comparer stands in for Claude, so no API key, network or cost is involved.
"""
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
