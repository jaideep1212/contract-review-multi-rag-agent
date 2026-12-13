"""report_document.py - the review report as one JSON document.

The JSON document is the report. Everything else is a view of it:
    excel_report.py   turns it into the Excel workbook (now)
    a web page        could show it and let the reviewer fill in the same fields (later)

    {
      "schema": "contract-review/report-1",
      "draft":    file, ids, created
      "settings": the close-match limit, the General limit, the score bands
      "choices":  values a reviewer can pick from lists (none at the moment)
      "ai":       null, or the models and token usage (not with --nollm)
      "summary":  null, or the AI's executive summary, team summaries and priorities
                  (not with --nollm)
      "sheets":   the five sheets, each with
                    "columns": what to show, in which order - key (path into a row), label,
                               type (text, score, label, input_choice, input_text), width
                    "rows":    one per draft part, see _row()
      "run":      what the agents did, timings, parsing warnings
    }

Every sheet has the same columns: Clause, Draft text, Closest knowledge-base passage,
Similarity score, Instructions, Generated text, Confidence score (and hidden Id, Headings, Part).

Every row has
  "reviewer":  {"instructions": ""} - filled in by the reviewer. Required where the similarity
               score is below "instructions_required_below" (0.80); left empty, the draft text
               is kept.
  "generated": {"text", "confidence", "reason"} - filled in by the report agent when it writes
               the final contract (final_contract.py).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from contract_review.common.models import DocType, Section
from contract_review.pipeline.classify import TEAM_SECTIONS

__all__ = ["BANDS", "Band", "Bands", "DOC_TYPE_NAMES", "NO_MATCH_SHEET", "SCHEMA",
           "TEAM_NAMES", "TEAM_ORDER", "USE_CHOICES", "build_report", "clause_name",
           "part_ids", "placement", "save_json", "source_label"]

SCHEMA = "contract-review/report-1"
NO_MATCH_SHEET = "No close match"
TEAM_ORDER = [Section.LEGAL, Section.MANUFACTURING, Section.SERVICE, Section.SUSTAINABILITY,
              Section.GENERAL]
TEAM_NAMES = {Section.LEGAL: "Legal", Section.MANUFACTURING: "Manufacturing",
              Section.SERVICE: "Service", Section.SUSTAINABILITY: "Sustainability",
              Section.GENERAL: "General (team not certain)"}
DOC_TYPE_NAMES = {DocType.SIGNED_CONTRACT: "signed contract",
                  DocType.PREVIOUS_VERSION: "earlier version of a contract",
                  DocType.TECHNICAL_DOC: "technical document",
                  DocType.REVIEW_COMMENT: "review comment",
                  DocType.CONTRACT_DRAFT: "draft"}
USE_CHOICES = {"knowledge_base": "Knowledge base", "draft_contract": "Draft contract"}
AI_VERDICTS = {"consistent": "Consistent", "deviates": "Deviates", "not_covered": "Not covered",
               "needs_manual_review": "Could not be checked", "unavailable": "Not available"}


# ---------- Score bands: numbers -> words ----------

@dataclass(frozen=True)
class Band:
    key: str            # very_close / close / partial / none
    match: str          # how one passage relates to the clause
    meaning: str        # what that means for the reader
    verdict: str        # the clause verdict when this is its best match


BANDS = {
    # The search compares meaning and wording; it cannot see that "one hour" and "two
    # hours" differ. So even the best band never claims the texts agree.
    "very_close": Band("very_close", "Very close match",
                       "covers the same point in very similar words - still check that "
                       "numbers, deadlines and limits are the same", "Well supported"),
    "close": Band("close", "Close match",
                  "same subject; numbers, deadlines or limits may differ - compare them",
                  "Well supported - check the details"),
    "partial": Band("partial", "Partial match",
                    "related subject, but it only partly covers the clause",
                    "Partly supported"),
    "none": Band("none", "No real match",
                 "nothing in the knowledge base deals with this clause",
                 "Not supported by the knowledge base"),
}
ENV_BANDS = {"strong": "REVIEW_STRONG_SCORE", "close": "REVIEW_CLOSE_SCORE",
             "weak": "REVIEW_WEAK_SCORE"}


@dataclass(frozen=True)
class Bands:
    """Similarity limits: >= strong very close, >= close close, >= weak partial, else none.
    `close` is also the limit for the team sheets (below it: "No close match")."""
    strong: float = 0.85
    close: float = 0.70
    weak: float = 0.60

    def __post_init__(self) -> None:
        if not -1.0 <= self.weak < self.close < self.strong <= 1.0:
            raise ValueError("review score limits must rise: REVIEW_WEAK_SCORE < "
                             "REVIEW_CLOSE_SCORE < REVIEW_STRONG_SCORE, all between -1 and 1 "
                             f"(got {self.weak}, {self.close}, {self.strong})")

    def band(self, score: float | None) -> Band:
        if score is None or score < self.weak:
            return BANDS["none"]
        if score < self.close:
            return BANDS["partial"]
        if score < self.strong:
            return BANDS["close"]
        return BANDS["very_close"]

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> Bands:
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values = {}
        for name, var in ENV_BANDS.items():
            raw = (os.environ.get(var) or "").strip()
            if raw:
                try:
                    values[name] = float(raw)
                except ValueError:
                    raise ValueError(f"{var} must be a number, got {raw!r}") from None
        return cls(**values)


# ---------- Names ----------

def clause_name(match) -> str:
    """'Clause 4.2 - Service Levels' (+ ' (one row of a table)')."""
    m = match.draft.metadata
    if m.clause_id:
        name = f"Clause {m.clause_id}"
        if m.heading_path:
            title = m.heading_path[-1]
            first, _, rest = title.partition(" ")
            name += f" - {rest if first == m.clause_id and rest else title}"
    else:
        name = m.heading_path[-1] if m.heading_path else "Unnumbered text"
    if m.element_type.value == "table_row":
        name += " (one row of a table)"
    return name


def source_label(hit) -> str:
    """'Service terms/service_terms.pdf, page 4, clause 4.2 (technical document)'."""
    m = hit.chunk.metadata
    parts = [m.source_file]
    if m.page_number:
        parts.append(f"page {m.page_number}")
    if m.clause_id:
        parts.append(f"clause {m.clause_id}")
    elif m.heading_path:
        parts.append(f"section \"{m.heading_path[-1]}\"")
    return ", ".join(parts) + f" ({DOC_TYPE_NAMES.get(m.doc_type, m.doc_type.value)})"


def _team(section: Section) -> str:
    return TEAM_NAMES[section].split(" (")[0]


# ---------- Which sheet, which id ----------

def placement(review, limit: float) -> dict[str, tuple]:
    """chunk id -> (team section, or None for "No close match"; [(team, best hit)] best
    first). The team sheets take parts filed under a team whose best passage reaches limit."""
    out = {}
    for m in review.matches:
        cid, s = m.draft.metadata.chunk_id, m.draft.metadata.section
        best = sorted((getattr(review, "section_best", {}) or {}).get(cid, {}).items(),
                      key=lambda kv: -kv[1].score)
        if not best and m.hits:                 # no per-team scores kept: use the hits
            seen = {}
            for h in m.hits:
                sec = h.chunk.metadata.section
                if sec in TEAM_SECTIONS and sec not in seen:
                    seen[sec] = h
            best = list(seen.items())
        ok = s in TEAM_SECTIONS and m.best_score is not None and m.best_score >= limit
        out[cid] = (s if ok else None, best)
    return out


def part_ids(review) -> dict[str, str]:
    """chunk id -> 'P1', 'P2', ... in the draft's order: the id of a part everywhere - in
    the JSON, in the workbook and in the AI's last call."""
    return {m.draft.metadata.chunk_id: f"P{i}" for i, m in enumerate(review.matches, start=1)}


# ---------- The document ----------

SHEET_COLUMNS = [
    {"key": "clause", "label": "Clause", "type": "text", "width": 28},
    {"key": "draft_text", "label": "Draft text", "type": "text", "width": 60},
    {"key": "matches.0.text", "label": "Closest knowledge-base passage", "type": "text",
     "width": 60},
    {"key": "matches.0.score", "label": "Similarity score", "type": "score", "width": 11},
    {"key": "reviewer.instructions", "label": "Instructions", "type": "input_text",
     "width": 45},
    {"key": "generated.text", "label": "Generated text", "type": "output_text", "width": 60},
    {"key": "generated.confidence", "label": "Confidence score", "type": "output_number",
     "width": 12},
    # technical columns, hidden in Excel: they let the report agent read the sheet back
    {"key": "id", "label": "Id", "type": "text", "width": 6, "hidden": True},
    {"key": "headings_text", "label": "Headings", "type": "text", "width": 30,
     "hidden": True},
    {"key": "part", "label": "Part", "type": "text", "width": 10, "hidden": True},
    {"key": "filed_under.section", "label": "Section", "type": "text", "width": 14,
     "hidden": True},
    {"key": "layout", "label": "Layout", "type": "json", "width": 30, "hidden": True},
    {"key": "matches.0.layout", "label": "Passage layout", "type": "json", "width": 30,
     "hidden": True},
]


def tidy_text(text: str) -> str:
    """Spaces tidied, line breaks kept: a list stays a list, paragraphs stay paragraphs."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def layout(meta) -> dict | None:
    """Where a part sits in its original document: a table row keeps its table, header and
    cells, so it can be written back as a table row. None for text."""
    if meta.table_cells is None:
        return None
    return {"kind": "table_row", "table": meta.table_key, "header": meta.table_header,
            "cells": list(meta.table_cells)}


# The AI's results per part, shown to the reviewer next to the similarity score so they can be
# read before the Instructions are written. Not in a report made with --nollm.
AI_COLUMNS = [
    {"key": "ai.verdict_label", "label": "AI verdict", "type": "label", "width": 14},
    {"key": "ai.explanation", "label": "AI explanation", "type": "text", "width": 55},
    {"key": "ai_suggestion.text", "label": "AI suggestion", "type": "text", "width": 45},
]


def _columns(with_ai: bool = False) -> list[dict]:
    cols = [dict(c) for c in SHEET_COLUMNS]
    if with_ai:
        at = next(i for i, c in enumerate(cols) if c["key"] == "matches.0.score") + 1
        cols[at:at] = [dict(c) for c in AI_COLUMNS]
    return cols


def suggestion_text(use: str, section: str, filed: str | None, reason: str) -> str:
    """'Use the knowledge-base wording. <reason>' (+ the team, if another than the sheet's)."""
    text = ("Use the knowledge-base wording. " if use == "knowledge_base"
            else "Keep the draft wording. ") + reason.strip()
    if filed and section != filed:
        try:
            text += f" Belongs to {TEAM_NAMES[Section(section)]}."
        except ValueError:
            pass
    return text


def _match(hit, bands: Bands, rank: int) -> dict:
    m = hit.chunk.metadata
    band = bands.band(hit.score)
    return {"rank": rank, "section": m.section.value, "section_label": _team(m.section),
            "score": round(hit.score, 4), "band": band.key, "band_label": band.match,
            "text": tidy_text(hit.chunk.text),
            "layout": layout(m),
            "source": {"label": source_label(hit), "file": m.source_file,
                       "page": m.page_number, "clause": m.clause_id,
                       "heading": m.heading_path[-1] if m.heading_path else None,
                       "doc_type": m.doc_type.value, "chunk_id": m.chunk_id}}


def _ai(a) -> dict | None:
    if a is None:
        return None
    text = a.summary + "".join(
        f"\n- {d.topic}: the draft says \"{d.draft_says}\"; the knowledge base says "
        f"\"{d.knowledge_base_says}\"" for d in a.differences)
    return {"verdict": a.status, "verdict_label": AI_VERDICTS.get(a.status, a.status),
            "summary": a.summary, "explanation": text, "model": a.model,
            "differences": [{"topic": d.topic, "draft_says": d.draft_says,
                             "knowledge_base_says": d.knowledge_base_says,
                             "passage": d.passage} for d in a.differences],
            "quotes": [{"passage": q.passage, "quote": q.quote} for q in a.evidence],
            "check_notes": list(a.notes)}


def _row(m, pid: str, decision, best: list, bands: Bands, *, no_match: bool,
         assessments, advice, general_below: float) -> dict:
    meta = m.draft.metadata
    filed = meta.section
    filed_label = _team(filed)
    confidence = round(decision.confidence, 4) if decision is not None else None
    if confidence is not None:
        filed_label += f" (confidence {confidence:.2f})"
    hits = [h for _, h in best[:2]] if no_match else m.hits[:1]
    row = {"id": pid, "chunk_id": meta.chunk_id, "position": meta.chunk_index,
           "clause": clause_name(m),
           "part": meta.element_type.value,
           "part_label": "Table row" if meta.element_type.value == "table_row" else "Text",
           "draft_text": tidy_text(m.draft.text),
           "layout": layout(meta),
           "filed_under": {"section": filed.value, "label": filed_label,
                           "confidence": confidence,
                           "reason": decision.reason if decision is not None and
                           filed == Section.GENERAL else None},
           "why_here": None,
           "headings": list(meta.heading_path),
           "headings_text": " > ".join(meta.heading_path),
           "matches": [_match(h, bands, i) for i, h in enumerate(hits, start=1)],
           "ai": _ai((assessments or {}).get(meta.chunk_id)),
           "ai_suggestion": None,
           "reviewer": {"instructions": ""},
           "generated": {"text": None, "confidence": None, "reason": None}}
    if no_match:
        if filed == Section.GENERAL:
            reason = decision.reason if decision is not None else "no team was certain"
            row["why_here"] = f"No team reached {general_below:.2f} confidence: {reason}."
        elif m.best_score is None:
            row["why_here"] = "Nothing similar in its team's documents."
        else:
            row["why_here"] = (f"Its best passage in its own team scores {m.best_score:.2f}, "
                               f"below {bands.close:.2f}.")
    a = (advice or {}).get(meta.chunk_id)
    if a is not None:
        row["ai_suggestion"] = {"use": a.use, "section": a.section, "reason": a.reason,
                                "text": suggestion_text(a.use, a.section, filed.value,
                                                        a.reason)}
    return row


def build_report(review, *, bands: Bands | None = None, general_below: float = 0.60,
                 instructions_below: float = 0.80,
                 only: Section | None = None, assessments: dict | None = None,
                 advice: dict | None = None, summary: dict | None = None,
                 ai_info: dict | None = None,
                 created: datetime | None = None) -> dict:
    """The JSON report document (a dict) for one review. assessments, advice, summary and
    ai_info come from the report agent's AI steps and are None with --nollm."""
    bands = bands or Bands()
    ids = part_ids(review)
    where_to = placement(review, bands.close)
    with_ai = assessments is not None or advice is not None      # AI columns unless --nollm
    decisions = {cid: d for d in getattr(review, "sections", []) for cid in d.chunk_ids}
    sheets = []
    for s in TEAM_SECTIONS:
        rows = [_row(m, ids[m.draft.metadata.chunk_id], decisions.get(m.draft.metadata.chunk_id),
                     [], bands, no_match=False, assessments=assessments, advice=advice,
                     general_below=general_below)
                for m in review.matches
                if where_to[m.draft.metadata.chunk_id][0] == s and (only in (None, s))]
        sheets.append({"id": s.value, "name": _team(s), "kind": "team",
                       "title": f"{TEAM_NAMES[s]} - draft parts and their closest "
                                f"{TEAM_NAMES[s]} passage",
                       "columns": _columns(with_ai),
                       "rows": rows})
    rows = []
    for m in review.matches:
        cid = m.draft.metadata.chunk_id
        sheet, best = where_to[cid]
        if sheet is None and only in (None, m.draft.metadata.section):
            rows.append(_row(m, ids[cid], decisions.get(cid), best, bands, no_match=True,
                             assessments=assessments, advice=advice,
                             general_below=general_below))
    sheets.append({"id": "no_close_match", "name": NO_MATCH_SHEET, "kind": "no_close_match",
                   "title": f"Draft parts with no close match (best similarity below "
                            f"{bands.close:.2f}) or no certain team",
                   "columns": _columns(with_ai),
                   "rows": rows})

    return {
        "schema": SCHEMA,
        "draft": {"file": review.source_file, "doc_id": review.doc_id, "run_id": review.run_id,
                  "created": (created or datetime.now()).isoformat(timespec="seconds")},
        "settings": {"close_match_limit": bands.close, "general_below": general_below,
                     "instructions_required_below": instructions_below,
                     "score_bands": {"very_close": bands.strong, "close": bands.close,
                                     "partial": bands.weak}},
        "choices": {},
        "ai": ai_info,
        "summary": summary,
        "sheets": sheets,
        "run": {"agents": [{"agent": r.agent, "clause_parts": r.clauses,
                            "seconds": round(r.seconds, 3)}
                           for r in getattr(review, "agent_runs", [])],
                "timings": dict(getattr(review, "timings", {}) or {}),
                "warnings": list(review.warnings)},
    }


def save_json(doc: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
