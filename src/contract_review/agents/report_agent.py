"""report_agent.py - turns the master agent's combined result into the review report.

    DraftReview (5 parts) ─► ReportAgent
        by default  1. the AI model compares every part with its passages (compare.py) -
                       one call per clause (its parts answered separately), several
                       clauses at a time; code verifies every quote
                    2. one last call takes all those results and writes the overview
                       (executive summary, team summaries, priorities) AND a suggestion for
                       every part: knowledge-base or draft wording, which section, and why
                       (report.py); code checks it before use
        always      3. the report document: one JSON document with four team sheets
                       (report_document.py) - the report itself
                    4. saved in the format set by REPORT_FORMAT in .env: the JSON file, or
                       the Excel workbook converted from it (excel_report.py)

    the reviewer fills in Instructions (required below INSTRUCTIONS_REQUIRED_BELOW, 0.80)

    workbook ─► ReportAgent.write_contract (final_contract.py)
                    5. refuses to start while Instructions are missing; then writes every
                       part (AI where instructed or untidy, the draft text otherwise), scores
                       every AI-written part with a second AI call, and the command writes
                       the Word contract and fills Generated text + Confidence score

The AI steps need a comparer (not with --nollm). Two models can share the work (.env):
    LLM_COMPARE_MODEL   the clause comparisons - many calls, so a cheaper model fits
    LLM_MODEL           the last call - it sees every result
(OpenAI gpt-... or Anthropic claude-...; LLM_COMPARE_MODEL empty = LLM_MODEL for both.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from contract_review.common.models import Section
from contract_review.retrieval.compare import Assessment, ClauseComparer
from contract_review.retrieval.report import group_clauses, write_overview
from contract_review.retrieval.report_document import (
    TEAM_NAMES,
    TEAM_ORDER,
    Bands,
    build_report,
    clause_name,
    part_ids,
    placement,
    save_json,
)

__all__ = ["FORMATS", "AIResult", "ReportAgent", "report_format"]

FORMATS = {"excel": ".xlsx", "json": ".json"}


def report_format(env_file: str | Path = ".env") -> str:
    """REPORT_FORMAT from .env: excel (the default when it is not set) or json."""
    import os

    from dotenv import load_dotenv
    load_dotenv(env_file, override=False)
    fmt = (os.environ.get("REPORT_FORMAT") or "excel").strip().lower()
    if fmt not in FORMATS:
        raise ValueError(f"REPORT_FORMAT must be one of {', '.join(FORMATS)}, got {fmt!r}")
    return fmt


@dataclass(frozen=True)
class AIResult:
    """What the AI steps produced - plain data for the report document."""
    assessments: dict[str, Assessment]
    advice: dict = field(default_factory=dict)       # chunk id -> PartAdvice (last call)
    summary: dict | None = None                      # executive summary, teams, priorities
    usage: str = ""                                  # one line for the screen
    info: dict = field(default_factory=dict)         # models and tokens, for the document
    failures: list = field(default_factory=list)     # screen lines on failed AI calls
    all_failed: bool = False                         # no call reached the model


class ReportAgent:
    def __init__(self, comparer: ClauseComparer | None = None, *, bands: Bands | None = None,
                 general_below: float = 0.60, instructions_below: float = 0.80,
                 overview_comparer: ClauseComparer | None = None,
                 tidy_comparer: ClauseComparer | None = None,
                 score_comparer: ClauseComparer | None = None) -> None:
        """comparer: None with --nollm - the report then has no AI columns.
        tidy_comparer, score_comparer: the final contract's smaller models for tidying and
        scoring (LLM_TIDY_MODEL, LLM_SCORE_MODEL); None = comparer."""
        self.comparer = comparer                                 # clause comparisons
        self.tidy_comparer = tidy_comparer
        self.score_comparer = score_comparer
        self.overview_comparer = overview_comparer or comparer   # the last call
        self.bands = bands or Bands()
        self.general_below = general_below
        self.instructions_below = instructions_below

    # --- 1 and 2: the AI steps (default; not with --nollm)
    def assess(self, review, teams: list[tuple[Section, list]]) -> AIResult:
        """teams: [(section, [ClauseMatches...])] - the parts to compare."""
        if self.comparer is None:
            raise ValueError("the AI steps need a model: run without --nollm")
        c, o = self.comparer, self.overview_comparer
        assessments = c.assess_all([m for _, ms in teams for m in ms])
        groups = group_clauses(teams, assessments, clause_name, TEAM_ORDER)
        overview = write_overview(o, groups, self._parts(review))
        comparers = [c] if o is c else [c, o]
        usage = "; ".join(_usage(x) for x in comparers)
        costs = [x.estimated_cost_usd for x in comparers]
        if len(comparers) > 1 and None not in costs:
            usage += f"; about ${sum(costs):.2f} in all"
        info = {"comparison_model": c.config.model, "suggestion_model": o.config.model,
                "calls": sum(x.calls for x in comparers),
                "input_tokens": sum(x.input_tokens for x in comparers),
                "output_tokens": sum(x.output_tokens for x in comparers),
                "estimated_cost_usd": None if None in costs else round(sum(costs), 4)}
        from contract_review.retrieval.compare import failure_report
        log = [r for c in comparers for r in c.call_log]
        return AIResult(assessments, overview.advice, _summary(overview, groups), usage, info,
                        failures=failure_report(log),
                        all_failed=bool(log) and all(r.status != "ok" for r in log))

    def _parts(self, review) -> dict[str, tuple]:
        """Part ids (the same as in the report) and where each part lands, for the last
        call."""
        ids, where_to = part_ids(review), placement(review, self.bands.close)
        parts = {}
        for m in review.matches:
            cid = m.draft.metadata.chunk_id
            sheet, best = where_to[cid]
            score = "none" if m.best_score is None else f"{m.best_score:.2f}"
            context = f"sheet: {TEAM_NAMES[sheet]}; best match {score}"
            if m.draft.metadata.section.value == "general":
                near = ", ".join(f"{s.value} {h.score:.2f}" for s, h in best[:2])
                context += f"; no certain team; closest teams: {near or 'none'}"
            parts[cid] = (ids[cid], context)
        return parts

    # --- 3: the report document
    def document(self, review, ai: AIResult | None = None, *,
                 only: Section | None = None) -> dict:
        return build_report(review, bands=self.bands, general_below=self.general_below,
                            instructions_below=self.instructions_below, only=only,
                            assessments=ai.assessments if ai else None,
                            advice=ai.advice if ai else None,
                            summary=ai.summary if ai else None, ai_info=ai.info if ai else None)

    # --- 4: saved in the format asked for
    def save(self, doc: dict, path: str | Path, fmt: str = "excel") -> Path:
        if fmt == "json":
            return save_json(doc, path)
        if fmt == "excel":
            from contract_review.retrieval.excel_report import write_workbook
            return write_workbook(doc, path)
        raise ValueError(f"unknown report format {fmt!r}: use one of {', '.join(FORMATS)}")


    # --- 5: the final contract, from the workbook the reviewer filled in
    def write_contract(self, parts: list) -> list:
        """Text and confidence for every part (final_contract.py). Parts that need the AI
        (Instructions given, or untidy text) need a comparer; the rest are kept from the
        draft. The caller has already checked that no Instructions are missing."""
        from contract_review.retrieval.final_contract import needs_tidy, write_contract
        if self.comparer is None and any(p.instructions or needs_tidy(p) for p in parts):
            raise ValueError("writing the contract needs an AI model for the parts with "
                             "instructions: set LLM_MODEL and its API key in .env")
        workers = self.comparer.config.workers if self.comparer is not None else 1
        return write_contract(parts, self.comparer, workers, tidy=self.tidy_comparer,
                              scorer=self.score_comparer)


def _summary(result, groups) -> dict:
    """The overview as plain data; priorities point at clauses by name, not by C-number."""
    by_id = {g.id: g for g in groups}
    ov = result.overview
    return {"executive_summary": ov.executive_summary if ov else None,
            "teams": [{"section": t.team, "text": t.summary} for t in ov.teams] if ov else [],
            "priorities": [{"clause": by_id[p.clause_id].name,
                            "section": by_id[p.clause_id].team.value,
                            "status": by_id[p.clause_id].status, "reason": p.reason}
                           for p in ov.priorities if p.clause_id in by_id] if ov else [],
            "problem": result.problem, "check_notes": list(result.notes)}


def _usage(c: ClauseComparer) -> str:
    cost = c.estimated_cost_usd
    return (f"{c.config.model}, {c.calls} call(s), {c.input_tokens:,} input / "
            f"{c.output_tokens:,} output tokens"
            + (f", about ${cost:.2f}" if cost is not None else ""))
