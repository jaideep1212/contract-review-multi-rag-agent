"""report.py - the final review report, written by the AI model from the retrieval results.

    retrieval results (review.py, *_retrieval_*.txt)
          │  for every draft clause: the passages found, with scores
          ▼
    compare.py   the model compares each clause with its passages; code verifies the quotes
          ▼
    report.py    the model writes the overview (executive summary, team summaries, priorities)
                 from the VERIFIED clause results only; code checks it and lays out the file
          ▼
    final report (*_report_*.txt)

What the model writes: the executive summary, one summary per team, the "review first" list with
reasons, and (through compare.py) the assessment of every clause. What code adds: the layout,
the counts, the sources of every quote (file, page), and the checks:
  - the overview is built from the verified clause results, never from raw passages, so it
    cannot bring in facts the clause checks did not confirm
  - every clause on the priority list must exist (the model refers to them by id: C1, C2, ...)
  - if the overview call fails, the report still has every clause; it says what is missing

Paragraphs of one clause are shown together under that clause (not repeated per paragraph).
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from contract_review.common.models import Section
from contract_review.pipeline.classify import render_sections

from .compare import STATUS_TEXT, Assessment, api_name

__all__ = ["ClauseGroup", "Overview", "group_clauses", "render_report", "write_overview"]

WIDTH = 100
STATUS_ORDER = ["deviates", "needs_manual_review", "not_covered", "unavailable", "consistent"]
STATUS_HEADINGS = {
    "deviates": "Clauses that DEVIATE from the knowledge base",
    "needs_manual_review": "Clauses the AI result COULD NOT BE CHECKED for - review manually",
    "not_covered": "Clauses NOT COVERED by the knowledge base",
    "unavailable": "Clauses without an AI result",
    "consistent": "Clauses CONSISTENT with the knowledge base",
}
STATUS_COUNT_WORDS = {"deviates": "deviate", "needs_manual_review": "could not be checked",
                      "not_covered": "not covered", "unavailable": "without AI result",
                      "consistent": "consistent"}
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


# ---------- Layout ----------

def _wrap(text: str, indent: str = "", sub: str | None = None) -> list[str]:
    return textwrap.wrap(" ".join(text.split()), width=WIDTH, initial_indent=indent,
                         subsequent_indent=indent if sub is None else sub) or [indent]


def _excerpt(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _source(match, passage: int, where) -> str:
    if 1 <= passage <= len(match.hits):
        return where(match.hits[passage - 1])
    return f"passage {passage}"


def _apis(*models: str) -> str:
    names = list(dict.fromkeys(api_name(m) for m in models))
    return " and ".join(f"{n} API" for n in names)


def render_report(review, groups: list[ClauseGroup], result: OverviewResult, *, model: str,
                  team_names: dict, where, retrieval_file: str | None = None,
                  usage_note: str | None = None, created: datetime | None = None,
                  general_below: float = 0.60, compare_model: str | None = None) -> str:
    """model: wrote the overview; compare_model: compared the clauses (None = model)."""
    created = created or datetime.now()
    compare_model = compare_model or model
    rule = "=" * WIDTH
    out = [rule, "CONTRACT DRAFT REVIEW - FINAL REPORT", rule,
           f"Draft:      {review.source_file}",
           f"Created:    {created:%Y-%m-%d %H:%M}"]
    if compare_model == model:
        out.append(f"Written by: {model} (an AI model) from the retrieval results")
    else:
        out += [f"Written by: {model} (summary) and {compare_model} (clause comparisons),",
                "            AI models, from the retrieval results"]
    if retrieval_file:
        out += _wrap(f"Evidence:   {retrieval_file} (every passage found for every clause)", "",
                     " " * 12)
    out += [""]
    out += _wrap("Everything in this report is a suggestion written by an AI model. It was "
                 "checked against the source documents where possible (quotes are verified "
                 "word for word), but it can still be wrong. A reviewer must confirm every "
                 "point before it is used. The draft's clauses and the matching passages were "
                 f"sent to the {_apis(model, compare_model)} to write it.")
    out += ["", "WHAT THE RESULTS MEAN", "-" * WIDTH]
    for key in ("consistent", "deviates", "not_covered", "needs_manual_review"):
        meaning = {
            "consistent": "the knowledge base says the same, including numbers and deadlines.",
            "deviates": "the knowledge base covers the same subject but differs in a concrete "
                        "point (a number, deadline, limit or obligation).",
            "not_covered": "the knowledge base does not deal with what the clause requires.",
            "needs_manual_review": "the AI's answer could not be verified against the "
                                   "documents.",
        }[key]
        out += _wrap(f"{STATUS_TEXT[key]}: {meaning}", "  ", "      ")

    ov = result.overview
    out += ["", "EXECUTIVE SUMMARY", "-" * WIDTH]
    out += _wrap(ov.executive_summary) if ov else _wrap(
        f"Not available: {result.problem}. The clause results below are complete.")

    by_id = {g.id: g for g in groups}
    out += ["", "REVIEW FIRST", "-" * WIDTH]
    if ov and ov.priorities:
        for i, p in enumerate(ov.priorities, start=1):
            g = by_id[p.clause_id]
            out += _wrap(f"{i}. {g.name} ({team_names[g.team]}) - {STATUS_TEXT[g.status]}",
                         "  ", "     ")
            out += _wrap(p.reason, "     ")
    else:
        first = [g for g in groups if g.status in ("deviates", "needs_manual_review")]
        out += [f"  - {g.name} ({team_names[g.team]}) - {STATUS_TEXT[g.status]}"
                for g in first] or ["  Nothing stands out."]

    out += ["", "NOT FOUND IN THE KNOWLEDGE BASE", "-" * WIDTH]
    out += _wrap("Parts of the draft that no document in the knowledge base deals with. There "
                 "is nothing to compare them with, so they need a reviewer's judgement.")
    missing = [(g, m, a) for g in groups for m, a in g.parts if a.status == "not_covered"]
    if not missing:
        out += ["", "  None: every part of the draft is dealt with somewhere in the knowledge "
                    "base."]
    for team in team_names:
        mine = [(g, m, a) for g, m, a in missing if g.team == team]
        if mine:
            out += ["", f"  {team_names[team]} ({len(mine)}):"]
        for g, m, a in mine:
            kind = " (table row)" if m.draft.metadata.element_type.value == "table_row" else ""
            out += _wrap(f"- {g.name}{kind}: \"{_excerpt(m.draft.text, 160)}\"", "    ",
                         "      ")
            out += _wrap(a.summary, "      ")

    if getattr(review, "sections", None):
        out += [""] + render_sections(review.sections, team_names, general_below, WIDTH)

    out += ["", "SUMMARY BY TEAM", "-" * WIDTH]
    team_text = {t.team: t.summary for t in ov.teams} if ov else {}
    for team in [t for t in team_names if any(g.team == t for g in groups)]:
        mine = [g for g in groups if g.team == team]
        counts = ", ".join(f"{sum(g.status == s for g in mine)} {STATUS_COUNT_WORDS[s]}"
                           for s in STATUS_ORDER if any(g.status == s for g in mine))
        out += _wrap(f"{team_names[team]}: {len(mine)} clause(s) - {counts}.", "  ")
        if team.value in team_text:
            out += _wrap(team_text[team.value], "      ")

    for team in [t for t in team_names if any(g.team == t for g in groups)]:
        out += ["", rule, team_names[team].upper(), rule]
        if team.value in team_text:
            out += [""] + _wrap(team_text[team.value])
        for status in STATUS_ORDER:
            mine = [g for g in groups if g.team == team and g.status == status]
            if not mine:
                continue
            out += ["", STATUS_HEADINGS[status], "-" * len(STATUS_HEADINGS[status])]
            for g in mine:
                out += [""] + _wrap(f"{g.name}", "")
                for m, a in g.parts:
                    out += _clause_part(m, a, len(g.parts) > 1, where)
    if result.notes:
        out += ["", "Checks on the overview:"] + [ln for n in result.notes
                                                 for ln in _wrap(f"- {n}", "  ")]
    if usage_note:
        out += ["", "-" * WIDTH] + _wrap(f"AI usage: {usage_note}")
    return "\n".join(out) + "\n"


def _clause_part(match, a: Assessment, several: bool, where) -> list[str]:
    out = []
    kind = "Table row" if match.draft.metadata.element_type.value == "table_row" else "Text"
    if several:
        out += _wrap(f"{kind}: \"{_excerpt(match.draft.text, 200)}\"", "  * ", "    ")
        indent = "    "
    else:
        out += _wrap(f"Draft: \"{_excerpt(match.draft.text)}\"", "  ", "  ")
        indent = "  "
    out += _wrap(f"{STATUS_TEXT[a.status]}. {a.summary}", indent)
    for d in a.differences:
        out += _wrap(f"- {d.topic}: the draft says \"{d.draft_says}\"; the knowledge base says "
                     f"\"{d.knowledge_base_says}\" ({_source(match, d.passage, where)})",
                     indent + "  ", indent + "    ")
    for q in a.evidence:
        out += _wrap(f"Quote: \"{q.quote}\" ({_source(match, q.passage, where)})",
                     indent + "  ", indent + "    ")
    for n in a.notes:
        out += _wrap(f"(check: {n})", indent + "  ")
    return out
