"""report.py - the report agent's last AI call, and the clause grouping it needs.

    compare.py   the model compares each draft part with its passages; code verifies quotes
          ▼
    report.py    one last call gets ALL those verified results and returns
                   - the overview: executive summary, team summaries, priorities
                   - a suggestion for every part (P1, P2, ...): knowledge-base or draft
                     wording, which section, and why
                 code checks the answer before use:
                   - priorities must name existing clauses (C1, C2, ...), at most 10
                   - suggestions must name existing parts; duplicates and unknown ids are
                     dropped, missing ones are counted in the check notes
          ▼
    report_document.py   the JSON report (Excel is converted from it)

Parts of one clause are grouped under that clause for the model (group_clauses).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from contract_review.common.models import Section

from .compare import STATUS_TEXT

__all__ = ["ClauseGroup", "Overview", "OverviewResult", "PartAdvice", "group_clauses",
           "write_overview"]

STATUS_ORDER = ["deviates", "needs_manual_review", "not_covered", "unavailable", "consistent"]
TEAM_KEYS = ("legal", "manufacturing", "service", "sustainability", "general")


# ---------- Grouping paragraphs into clauses ----------

@dataclass
class ClauseGroup:
    """One clause of the draft: all its checked paragraphs / table rows, in draft order."""
    id: str                                   # C1, C2, ... - how the model refers to it
    team: Section
    name: str                                 # "Clause 4.2 - Service Levels"
    parts: list = field(default_factory=list)  # [(ClauseMatches, Assessment)]

    @property
    def status(self) -> str:
        """The most important status among its parts (deviates first)."""
        statuses = {a.status for _, a in self.parts}
        return next(s for s in STATUS_ORDER if s in statuses)


def group_clauses(teams, assessments: dict, clause_name, team_order) -> list[ClauseGroup]:
    """teams: [(section, [ClauseMatches...])] from review.py, in team and draft order."""
    groups: list[ClauseGroup] = []
    by_key: dict[tuple, ClauseGroup] = {}
    for section, matches in teams:
        for m in matches:
            a = assessments.get(m.draft.metadata.chunk_id)
            if a is None:
                continue
            name = clause_name(m).replace(" (one row of a table)", "")
            key = (section, name)
            if key not in by_key:
                by_key[key] = ClauseGroup(id=f"C{len(groups) + 1}", team=section, name=name)
                groups.append(by_key[key])
            by_key[key].parts.append((m, a))
    return groups


# ---------- What the model writes for the overview (sent as a JSON schema) ----------

class TeamSummary(BaseModel):
    team: Literal["legal", "manufacturing", "service", "sustainability", "general"]
    summary: str = Field(description="Two to four plain sentences for that team")

    @field_validator("team", mode="before")
    @classmethod
    def _lowercase(cls, v):
        return v.strip().lower() if isinstance(v, str) else v


class Priority(BaseModel):
    clause_id: str = Field(description="The clause id from the list, e.g. C3")
    reason: str = Field(description="One plain sentence: why a reviewer should look first")


TEAM_VALUES = ("legal", "manufacturing", "service", "sustainability")


class PartAdvice(BaseModel):
    part_id: str = Field(description="The part id from the list, e.g. P7")
    use: Literal["knowledge_base", "draft_contract"] = Field(
        description="Which wording the final contract should take for this part")
    section: Literal["legal", "manufacturing", "service", "sustainability"] = Field(
        description="The team whose part of the final contract this belongs to")
    reason: str = Field(description="One plain sentence explaining the suggestion")

    @field_validator("use", "section", mode="before")
    @classmethod
    def _normalise(cls, v):
        return v.strip().lower().replace(" ", "_") if isinstance(v, str) else v


class Overview(BaseModel):
    executive_summary: str = Field(description="One short paragraph for a manager who is not a "
                                               "lawyer or engineer")
    teams: list[TeamSummary]
    priorities: list[Priority] = Field(description="At most 10 clauses, most important first")
    advice: list[PartAdvice] = Field(default_factory=list, description=(
        "One entry for EVERY part id (P1, P2, ...) in the list"))


OVERVIEW_SYSTEM = """You write the overview of a contract review report for Vestas. You get the \
results of a clause-by-clause comparison of a draft contract with Vestas' knowledge base. \
Every result was already checked against the source documents.

Use ONLY these results - no outside knowledge, no new facts, no legal advice. Write for readers \
who are not lawyers or engineers: plain words, no jargon, no mention of "passages", "scores" or \
"AI".

executive_summary: what the draft looks like overall against the knowledge base - where it \
deviates, what is not covered, what is consistent.
teams: one entry for every team that has clauses.
priorities: the clauses a reviewer should look at first (deviations with real impact such as \
response times, liability, deadlines; then clauses that could not be checked), each with a \
one-sentence reason. Refer to clauses only by their id (C1, C2, ...).
advice: when the results list part ids (P1, P2, ...), give one entry for EVERY part:
- use "knowledge_base" when the draft deviates from the knowledge base in a way that weakens \
a protection, deadline, limit or obligation the knowledge base sets, or leaves one out;
- use "draft_contract" when the draft is consistent with the knowledge base, is more specific \
or stricter without contradicting it, or the knowledge base does not cover the point (there is \
nothing to take from it); also for signature blocks and drafting notes;
- section: the team the part is filed under; for a part on the "no close match" sheet, choose \
the team whose subject it is, normally one of its closest teams;
- reason: one plain sentence based only on the results.
These are suggestions; a reviewer decides."""


def _overview_prompt(groups: list[ClauseGroup], parts: dict[str, tuple] | None = None) -> str:
    """parts: chunk id -> (part id, context such as "sheet: Service; best match 0.82")."""
    lines = ["CLAUSE RESULTS"]
    for g in groups:
        lines += ["", f"{g.id} | team: {g.team.value} | {g.name} | overall: "
                      f"{STATUS_TEXT[g.status]}"]
        for m, a in g.parts:
            label = ""
            if parts and m.draft.metadata.chunk_id in parts:
                pid, context = parts[m.draft.metadata.chunk_id]
                label = f"{pid} [{context}; draft: \"{_excerpt(m.draft.text, 160)}\"] "
            lines.append(f"- {label}{STATUS_TEXT[a.status]}: {a.summary}")
            lines += [f"  difference - {d.topic}: draft \"{d.draft_says}\"; knowledge base "
                      f"\"{d.knowledge_base_says}\"" for d in a.differences]
    return "\n".join(lines)


@dataclass
class OverviewResult:
    overview: Overview | None
    problem: str | None = None                # why there is no overview
    notes: list[str] = field(default_factory=list)
    advice: dict[str, PartAdvice] = field(default_factory=dict)   # chunk id -> suggestion


OVERVIEW_MAX_TOKENS = 16000      # the last call answers for every part: allow a longer answer


def write_overview(comparer, groups: list[ClauseGroup],
                   parts: dict[str, tuple] | None = None) -> OverviewResult:
    """The last model call: overview, and - with parts - a suggestion for every part.
    The answer is checked before it is used."""
    if not groups:
        return OverviewResult(None, "there were no clause results to summarise")
    limit = max(OVERVIEW_MAX_TOKENS, comparer.config.max_tokens) if parts else None
    parsed, problem = comparer.ask(OVERVIEW_SYSTEM, _overview_prompt(groups, parts), Overview,
                                   max_tokens=limit, purpose="overview and suggestions",
                                   item=f"all clauses ({len(groups)} clauses, "
                                        f"{len(parts or {})} parts)")
    if parsed is None:
        return OverviewResult(None, problem)
    known = {g.id for g in groups}
    notes, priorities, seen = [], [], set()
    for p in parsed.priorities:
        cid = p.clause_id.strip().upper()
        if cid not in known:
            notes.append(f"priority for unknown clause '{p.clause_id}' removed")
        elif cid not in seen:
            seen.add(cid)
            priorities.append(p.model_copy(update={"clause_id": cid}))
    if len(priorities) > 10:
        notes.append(f"priority list shortened from {len(priorities)} to 10")
        priorities = priorities[:10]
    teams_present = {g.team.value for g in groups}
    team_entries = [t for t in parsed.teams if t.team in teams_present]
    overview = parsed.model_copy(update={"priorities": priorities, "teams": team_entries})
    advice: dict[str, PartAdvice] = {}
    if parts:
        by_id = {pid: cid for cid, (pid, _) in parts.items()}
        for a in parsed.advice:
            pid = a.part_id.strip().upper()
            if pid not in by_id:
                notes.append(f"suggestion for unknown part '{a.part_id}' removed")
            elif by_id[pid] not in advice:
                advice[by_id[pid]] = a.model_copy(update={"part_id": pid})
        missing = len(parts) - len(advice)
        if missing:
            notes.append(f"no suggestion for {missing} of {len(parts)} part(s)")
    return OverviewResult(overview, None, notes, advice)


# ---------- Helpers ----------

def _excerpt(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
