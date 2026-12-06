"""report_agent.py - writes the review's reports from the master agent's combined result.

    DraftReview (5 parts) ─► ReportAgent
        always      the Excel workbook (excel_report.py): four team sheets, a "No close
                    match" sheet and the reviewer's columns
        with --llm  1. the AI model compares every clause with its passages (compare.py) -
                       one call per part, several at a time; code verifies every quote
                    2. one last call takes all those results and writes the overview
                       (executive summary, team summaries, priorities) AND a suggestion for
                       every part of the workbook: knowledge base or draft wording, which
                       section, and why (report.py); code checks it before use
                    3. the final report text and the workbook with the AI columns

The AI steps need a comparer (only with --llm). Two models can share the work (.env):
    LLM_COMPARE_MODEL   the clause comparisons - many calls, so a cheaper model fits
    LLM_MODEL           the overview - one call that sees every result
(OpenAI gpt-... or Anthropic claude-...; LLM_COMPARE_MODEL empty = LLM_MODEL for both.)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from contract_review.common.models import Section
from contract_review.retrieval.compare import Assessment, ClauseComparer
from contract_review.retrieval.report import group_clauses, render_report, write_overview

__all__ = ["ReportAgent", "ReportResult"]


@dataclass(frozen=True)
class ReportResult:
    text: str
    assessments: dict[str, Assessment]
    usage: str
    advice: dict = field(default_factory=dict)    # chunk id -> PartAdvice (last call)


class ReportAgent:
    def __init__(self, comparer: ClauseComparer | None, *, team_names: dict, team_order: list,
                 clause_name: Callable, where: Callable, general_below: float = 0.60,
                 overview_comparer: ClauseComparer | None = None, bands=None) -> None:
        """comparer: None without --llm - the agent then writes the workbook only."""
        self.comparer = comparer                              # clause comparisons
        self.overview_comparer = overview_comparer or comparer   # the overview
        self.team_names = team_names
        self.team_order = team_order
        self.clause_name = clause_name
        self.where = where
        self.general_below = general_below
        self.bands = bands

    def write(self, review, teams: list[tuple[Section, list]], *,
              retrieval_file: str | None = None) -> ReportResult:
        """The final report text (needs a comparer).
        teams: [(section, [ClauseMatches...])] - the 5 parts, in report order."""
        if self.comparer is None:
            raise ValueError("the final report text needs an AI model: run with --llm")
        c, o = self.comparer, self.overview_comparer
        wanted = [m for _, ms in teams for m in ms]
        assessments = c.assess_all(wanted)
        groups = group_clauses(teams, assessments, self.clause_name, self.team_order)
        overview = write_overview(o, groups, self._parts(review, groups))
        usage = _usage(c) if o is c else f"{_usage(c)}; {_usage(o)}"
        costs = [x.estimated_cost_usd for x in ({c, o})]
        if o is not c and None not in costs:
            usage += f"; about ${sum(costs):.2f} in all"
        text = render_report(review, groups, overview, model=o.config.model,
                             compare_model=c.config.model,
                             team_names=self.team_names, where=self.where,
                             retrieval_file=retrieval_file, usage_note=usage,
                             general_below=self.general_below)
        return ReportResult(text, assessments, usage, overview.advice)

    def _parts(self, review, groups) -> dict[str, tuple]:
        """Part ids and where each part lands in the workbook, for the last call."""
        from contract_review.retrieval.excel_report import NO_MATCH_SHEET, placement
        from contract_review.retrieval.review import Bands
        where_to = placement(review, (self.bands or Bands()).close)
        parts, n = {}, 0
        for g in groups:
            for m, _ in g.parts:
                cid = m.draft.metadata.chunk_id
                sheet, best = where_to.get(cid, (None, []))
                n += 1
                if sheet is not None:
                    context = (f"sheet: {self.team_names[sheet]}; best match "
                               f"{m.best_score:.2f}")
                else:
                    near = ", ".join(f"{s.value} {h.score:.2f}" for s, h in best[:2])
                    context = (f"sheet: {NO_MATCH_SHEET}; filed under "
                               f"{m.draft.metadata.section.value}; closest teams: "
                               f"{near or 'none'}")
                parts[cid] = (f"P{n}", context)
        return parts

    def write_excel(self, review, path, *, assessments: dict | None = None,
                    advice: dict | None = None):
        """The Excel workbook; with the results of write it adds the AI columns."""
        from contract_review.retrieval.excel_report import write_workbook
        from contract_review.retrieval.review import Bands
        return write_workbook(review, path, bands=self.bands or Bands(),
                              team_names=self.team_names, clause_name=self.clause_name,
                              where=self.where, assessments=assessments,
                              general_below=self.general_below, advice=advice)


def _usage(c: ClauseComparer) -> str:
    cost = c.estimated_cost_usd
    return (f"{c.config.model}, {c.calls} call(s), {c.input_tokens:,} input / "
            f"{c.output_tokens:,} output tokens"
            + (f", about ${cost:.2f}" if cost is not None else ""))
