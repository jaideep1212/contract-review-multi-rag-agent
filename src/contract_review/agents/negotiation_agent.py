"""negotiation_agent.py - the negotiation expert: how likely is the final contract accepted?

    review:       master agent ──► draft store (the draft's parts and vectors, per review id)
    negotiation:  final Word contract (as sent, also edited by hand) ──► NegotiationAgent
                      parse + chunk + embed the final contract (same pipeline and model)
                      match it to the draft by meaning (vectors), clause by clause
                      the LLM judges every matched clause: a proposed change or not?
                      score = 100 x (1 - weighted changed clauses / weighted clauses)

The score follows the case: the more clauses with proposed changes, the lower the score, and
changes in service terms weigh most (NEGOTIATION_WEIGHT_* in .env; Service 2.0 by default).
The template's fixed sections (1 front matter, 6 schedules and signatures) are copied from the
draft: an edit there is listed in the report, but not scored and not sent to the LLM.

What is compared: the FINAL contract with the ORIGINAL draft - the counterparty sees every
difference from their draft as a proposed change, written by the AI or typed by the reviewer.
The workbook is not read: manual edits in Word count without updating it.

Matching, by meaning:
  1. every final part goes to its most similar draft part (cosine, same heading +0.05) if
     the similarity reaches NEGOTIATION_MATCH_MIN (0.75); parts of a draft clause form it again
  2. a final part below the limit belongs to the clause its neighbours (same heading) went to
  3. draft clauses without final text and final clauses without a draft clause are paired if
     they are alike (NEGOTIATION_PAIR_MIN, 0.60) - a clause rewritten beyond recognition
  4. what is left: draft clauses deleted, final clauses added (their section by the votes of
     the most similar draft parts)
Judging: identical text (ignoring spaces and punctuation) is unchanged without a call; every
other pair goes to the LLM, which also says when the matching paired different clauses. A
failed call counts as a change (the cautious side) and is marked.

    python -m contract_review.agents.negotiation_agent <final_contract.docx> [--review-id ID]
    python -m contract_review.agents.negotiation_agent --list-reviews
    python -m contract_review.agents.negotiation_agent --delete-review <review id>

Writes <final>_negotiation_<t>.xlsx (or .json, REPORT_FORMAT) and
<final>_negotiation_usage_<t>.csv next to the final contract (or in --out-dir).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from contract_review.common.models import Section

__all__ = ["ClauseResult", "NegotiationAgent", "NegotiationConfig", "NegotiationResult",
           "build_document", "main"]

DEFAULT_WEIGHTS = {Section.SERVICE: 2.0, Section.LEGAL: 1.0, Section.MANUFACTURING: 1.0,
                   Section.SUSTAINABILITY: 1.0, Section.GENERAL: 0.5}
SECTION_NAMES = {Section.LEGAL: "Legal", Section.MANUFACTURING: "Manufacturing",
                 Section.SERVICE: "Service", Section.SUSTAINABILITY: "Sustainability",
                 Section.GENERAL: "General"}
FIXED = "fixed"                        # template sections 1 and 6: listed, not scored


def section_name(section: str) -> str:
    if section == FIXED:
        return "Fixed section (not scored)"
    try:
        return SECTION_NAMES[Section(section)]
    except ValueError:
        return section
HEADING_BONUS = 0.05                   # same heading on both sides: a small push, not a rule
NEIGHBOURS = 5                         # draft parts that vote on an added clause's section
GENERAL_BELOW = 0.50                   # an added clause this far from every draft part
# lines write_word adds that are not contract text
NOT_CONTRACT = re.compile(r"^(final contract|prepared from .+ on \d{4}-\d{2}-\d{2}\.?)$", re.I)
FAILED_NOTE = re.compile(r"\s*\[AI rewrite failed - draft text used; see the workbook\]")


# ---------- settings ----------

@dataclass(frozen=True)
class NegotiationConfig:
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    match_min: float = 0.75            # a final part this close to a draft part is its version
    pair_min: float = 0.60             # an unmatched draft and final clause this alike: a pair
    workers: int = 4

    def __post_init__(self) -> None:
        if not 0 < self.pair_min <= self.match_min <= 1:
            raise ValueError("need 0 < NEGOTIATION_PAIR_MIN <= NEGOTIATION_MATCH_MIN <= 1")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("NEGOTIATION_WEIGHT_* must not be negative")

    def weight(self, section: str) -> float:
        if section == FIXED:
            return 0.0
        try:
            return float(self.weights.get(Section(section), 1.0))
        except ValueError:
            return float(self.weights.get(Section.GENERAL, 0.5))

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> NegotiationConfig:
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)

        def number(var: str, default: float) -> float:
            raw = (os.environ.get(var) or "").strip()
            try:
                return float(raw) if raw else default
            except ValueError as exc:
                raise ValueError(f"{var}={raw!r} is not a number") from exc

        weights = {s: number(f"NEGOTIATION_WEIGHT_{s.name}", w)
                   for s, w in DEFAULT_WEIGHTS.items()}
        return cls(weights=weights,
                   match_min=number("NEGOTIATION_MATCH_MIN", 0.75),
                   pair_min=number("NEGOTIATION_PAIR_MIN", 0.60),
                   workers=int(number("LLM_WORKERS", 4)))


# ---------- the parts and the results ----------

@dataclass
class FinalPart:
    index: int                          # position in the final contract
    clause_key: str                     # its heading path
    headings: list[str]
    text: str
    vector: list[float]


@dataclass
class ClausePair:
    clause: str
    section: str
    draft: list                         # DraftPart, draft order
    final: list[FinalPart]              # final order
    similarity: float | None            # best part similarity (or clause similarity)
    matched_by: str                     # parts / neighbours / paired / deleted / added


@dataclass
class ClauseResult:
    clause: str
    section: str
    weight: float
    verdict: str                        # unchanged / changed / deleted / added
    draft_text: str
    final_text: str
    similarity: float | None
    change: str
    reason: str
    decided_by: str                     # identical text / LLM / no match / LLM failed /
    draft_parts: list[str]              # not scored

    @property
    def is_change(self) -> bool:
        """A proposed change that counts in the score (fixed sections never count)."""
        return self.verdict != "unchanged" and self.section != FIXED

    @property
    def edited_fixed(self) -> bool:
        return self.section == FIXED and self.verdict != "unchanged"


@dataclass
class NegotiationResult:
    score: int                          # 0-100: likelihood of acceptance
    changed_weight: float
    total_weight: float
    clauses: list[ClauseResult]
    by_section: dict[str, dict]         # section -> clauses, changed, weight

    @property
    def fixed_edits(self) -> list[ClauseResult]:
        """Edits in the template's fixed sections: mentioned, not scored."""
        return [r for r in self.clauses if r.edited_fixed]


class ClauseVerdict(BaseModel):
    same_clause: bool = Field(description="True if the final text deals with the same subject "
                                          "as the draft clause; false if it was matched to an "
                                          "unrelated clause")
    changed: bool = Field(description="True if the counterparty would see a proposed change")
    change: str = Field(description="One sentence: what was changed; empty if nothing")
    reason: str = Field(description="One or two sentences: why")


JUDGE_SYSTEM = """\
You are a contract negotiation expert at Vestas. You compare ONE clause of the counterparty's \
DRAFT contract with the same clause in the FINAL contract Vestas will send back.

Decide:
- same_clause: does the final text deal with the same subject as the draft clause (true), or \
was it paired with an unrelated clause (false)?
- changed: would the counterparty see a proposed change? TRUE for any change of rights, \
obligations, numbers, amounts, dates, deadlines, percentages, scope, conditions, liability, \
parties, or an added or removed obligation or sentence of substance - however small. FALSE if \
the only differences are wording with the same legal effect, spelling, punctuation, \
numbering, capitalisation or formatting.
- change: one sentence on what was changed (empty if nothing).
- reason: one or two sentences why.
Table rows are written 'Column: value; Column: value'."""


# ---------- the agent ----------

class NegotiationAgent:
    """Scores the final contract against the stored draft. The LLM judges the clauses; the
    matching uses the vectors; the score is the case's rule, applied to the LLM's verdicts."""

    def __init__(self, comparer, config: NegotiationConfig | None = None) -> None:
        self.comparer = comparer
        self.config = config or NegotiationConfig()

    # --- the final contract
    @staticmethod
    def final_parts(path: str | Path, embedder, *, chunk_config=None,
                    parse_config=None) -> list[FinalPart]:
        """Parse, chunk and embed the final contract like the draft was (in memory)."""
        from contract_review.common.models import DocType, SourceInfo
        from contract_review.pipeline.chunk import chunk, new_run_id
        from contract_review.pipeline.parse import parse
        from contract_review.pipeline.retrieve import QUERY_TYPES
        doc = parse(path, SourceInfo(doc_type=DocType.CONTRACT_DRAFT), config=parse_config)
        chunks = []
        for c in chunk(doc, run_id=new_run_id(), config=chunk_config):
            if c.metadata.element_type not in QUERY_TYPES:
                continue
            text = FAILED_NOTE.sub("", c.text).strip()
            if text and not NOT_CONTRACT.match(" ".join(text.split())):
                chunks.append(c.model_copy(update={"text": text}) if text != c.text else c)
        embedded = embedder.embed_chunks(chunks)
        return [FinalPart(index=i, clause_key=" > ".join(e.chunk.metadata.heading_path)
                          or f"#{e.chunk.metadata.chunk_id}",
                          headings=list(e.chunk.metadata.heading_path),
                          text=e.chunk.text, vector=list(e.vector))
                for i, e in enumerate(embedded)]

    # --- matching
    def match(self, draft: list, final: list[FinalPart]) -> list[ClausePair]:
        """Clause pairs by meaning: see the module text for the four steps."""
        import numpy as np
        cfg = self.config
        clauses: dict[str, list] = {}
        for p in draft:
            clauses.setdefault(p.clause_key, []).append(p)
        if not final:
            return [self._pair(ps, [], None, "deleted") for ps in clauses.values()]
        if not draft:
            return [self._added(g, [], None) for g in _groups(final).values()]

        row = {id(f): i for i, f in enumerate(final)}         # matrix row of a final part
        D = _unit(np.array([p.vector for p in draft], dtype=float))
        F = _unit(np.array([f.vector for f in final], dtype=float))
        sim = F @ D.T                                           # final x draft
        bonus = np.array([[HEADING_BONUS if _last(f.headings) and
                           _last(f.headings) == _last(p.headings) else 0.0
                           for p in draft] for f in final])
        best = (sim + bonus).argmax(axis=1)

        # 1. parts: each final part to its closest draft part's clause
        owner: dict[int, str] = {}                              # row -> draft clause key
        part_sim: dict[int, float] = {}
        for i in range(len(final)):
            d = int(best[i])
            if sim[i, d] + bonus[i, d] >= cfg.match_min:
                owner[i] = draft[d].clause_key
                part_sim[i] = float(sim[i, d])
        how = dict.fromkeys(owner, "parts")

        # 2. neighbours: an unmatched part joins the clause its heading-mates went to
        new_groups: dict[str, list[FinalPart]] = {}
        for key, group in _groups(final).items():
            votes: dict[str, int] = {}
            for f in group:
                if row[id(f)] in owner:
                    votes[owner[row[id(f)]]] = votes.get(owner[row[id(f)]], 0) + 1
            if votes:
                target = max(votes, key=votes.get)
                for f in group:
                    if row[id(f)] not in owner:
                        owner[row[id(f)]], how[row[id(f)]] = target, "neighbours"
            else:
                new_groups[key] = group

        assigned: dict[str, list[FinalPart]] = {}
        for i, f in enumerate(final):
            if i in owner:
                assigned.setdefault(owner[i], []).append(f)

        pairs = []
        for key, parts in clauses.items():
            if key in assigned:
                fs = assigned[key]
                sims = [part_sim[row[id(f)]] for f in fs if row[id(f)] in part_sim]
                by = "parts" if all(how[row[id(f)]] == "parts" for f in fs) else "neighbours"
                pairs.append(self._pair(parts, fs, max(sims) if sims else None, by))

        # 3. pair what is left on both sides, most alike first
        lonely = [k for k in clauses if k not in assigned]
        drow = {id(p): i for i, p in enumerate(draft)}
        centroid = {k: _unit(D[[drow[id(p)] for p in clauses[k]]].mean(axis=0))
                    for k in lonely}
        candidates = []
        for gk, group in new_groups.items():
            fc = _unit(F[[row[id(f)] for f in group]].mean(axis=0))
            for k in lonely:
                same = _last(group[0].headings) and _last(group[0].headings) == \
                    _last(clauses[k][0].headings)
                candidates.append((float(fc @ centroid[k]) + (HEADING_BONUS if same else 0),
                                   gk, k))
        used_f, used_d = set(), set()
        for score, gk, k in sorted(candidates, reverse=True):
            if score < cfg.pair_min or gk in used_f or k in used_d:
                continue
            used_f.add(gk)
            used_d.add(k)
            pairs.append(self._pair(clauses[k], new_groups[gk], round(score, 4), "paired"))

        # 4. deleted and added
        pairs += [self._pair(clauses[k], [], None, "deleted") for k in lonely if k not in used_d]
        for gk, group in new_groups.items():
            if gk not in used_f:
                rows = sim[[row[id(f)] for f in group]].max(axis=0)    # per draft part
                pairs.append(self._added(group, draft, rows))
        return sorted(pairs, key=_position)

    def _pair(self, draft_parts, final_parts, similarity, by) -> ClausePair:
        first = draft_parts[0]
        return ClausePair(clause=first.clause, section=first.section, draft=draft_parts,
                          final=final_parts, similarity=similarity, matched_by=by)

    def _added(self, group: list[FinalPart], draft, rows) -> ClausePair:
        """A clause only in the final contract; its section by the closest draft parts."""
        section = Section.GENERAL.value
        if draft and rows is not None and float(rows.max()) >= GENERAL_BELOW:
            votes: dict[str, float] = {}
            for i in rows.argsort()[::-1][:NEIGHBOURS]:
                votes[draft[i].section] = votes.get(draft[i].section, 0.0) + float(rows[i])
            section = max(votes, key=votes.get)
        title = group[0].headings[-1] if group[0].headings else "Text without a heading"
        return ClausePair(clause=f"{title} (new in the final contract)", section=section,
                          draft=[], final=group, similarity=None, matched_by="added")

    # --- judging
    def judge(self, pairs: list[ClausePair]) -> list[ClauseResult]:
        with ThreadPoolExecutor(max_workers=max(1, self.config.workers)) as pool:
            return list(pool.map(self._judge, pairs))

    def _judge(self, p: ClausePair) -> ClauseResult:
        draft_text = "\n".join(d.text for d in p.draft)
        final_text = "\n".join(f.text for f in p.final)
        result = ClauseResult(clause=p.clause, section=p.section,
                              weight=self.config.weight(p.section), verdict="unchanged",
                              draft_text=draft_text, final_text=final_text,
                              similarity=p.similarity, change="", reason="",
                              decided_by="identical text",
                              draft_parts=[d.part_id for d in p.draft])
        if not p.final:
            result.verdict = "deleted"
            result.decided_by = "not scored" if p.section == FIXED else "no match"
            result.change = "The clause is not in the final contract."
            result.reason = "No text of the final contract comes close to it in meaning."
            return result
        if not p.draft:
            result.verdict = "added"
            result.decided_by = "not scored" if p.section == FIXED else "no match"
            result.change = "A clause the draft does not have."
            result.reason = "No clause of the draft comes close to it in meaning."
            return result
        if _norm(draft_text) == _norm(final_text):
            result.reason = "Same text as the draft."
            return result
        if p.section == FIXED:                     # mentioned, not judged, not scored
            result.verdict, result.decided_by = "changed", "not scored"
            result.change = "Edited in the final contract."
            result.reason = ("A fixed section of the template (copied from the draft): the "
                             "edit is listed, not scored.")
            return result
        content = (f"CLAUSE: {p.clause}\n\nDRAFT (counterparty):\n{draft_text}\n\n"
                   f"FINAL (Vestas):\n{final_text}")
        answer, problem = self.comparer.ask(JUDGE_SYSTEM, content, ClauseVerdict,
                                            max_tokens=1500, purpose="negotiation judge",
                                            item=p.clause)
        if answer is None:
            result.verdict, result.decided_by = "changed", "LLM failed"
            result.reason = (f"Not judged ({problem}); counted as a change to be on the "
                             "cautious side - check it.")
            return result
        result.decided_by = "LLM"
        result.change, result.reason = answer.change.strip(), answer.reason.strip()
        if not answer.same_clause:
            result.verdict = "changed"
            result.reason = f"Paired with a different clause - check it. {result.reason}"
        elif answer.changed:
            result.verdict = "changed"
        return result

    # --- the score
    def score(self, results: list[ClauseResult]) -> NegotiationResult:
        total = sum(r.weight for r in results)
        changed = sum(r.weight for r in results if r.is_change)
        score = 100 if total == 0 else round(100 * (1 - changed / total))
        by_section: dict[str, dict] = {}
        for s in DEFAULT_WEIGHTS:
            rs = [r for r in results if r.section == s.value]
            if rs:
                by_section[s.value] = {"clauses": len(rs),
                                       "changed": sum(r.is_change for r in rs),
                                       "weight": self.config.weight(s.value)}
        return NegotiationResult(score=max(0, min(100, score)), changed_weight=changed,
                                 total_weight=total, clauses=results, by_section=by_section)

    def assess(self, draft: list, final: list[FinalPart]) -> NegotiationResult:
        return self.score(self.judge(self.match(draft, final)))


# ---------- helpers ----------

def _unit(a):
    import numpy as np
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(norm == 0, 1, norm)


def _last(headings: list[str]) -> str:
    return " ".join(headings[-1].lower().split()) if headings else ""


def _norm(text: str) -> str:
    """Spaces, punctuation and capitals do not make a change."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def _groups(final: list[FinalPart]) -> dict[str, list[FinalPart]]:
    out: dict[str, list[FinalPart]] = {}
    for f in final:
        out.setdefault(f.clause_key, []).append(f)
    return out


def _position(p: ClausePair) -> tuple:
    """Draft order; an added clause goes where it is in the final contract."""
    if p.draft:
        return (p.draft[0].order, 0)
    return (10**8 + p.final[0].index, 1)


# ---------- the report ----------

VERDICT_NAMES = {"unchanged": "Unchanged", "changed": "Changed", "deleted": "Deleted",
                 "added": "Added"}
CLAUSE_COLUMNS = [
    {"key": "clause", "label": "Clause", "type": "text", "width": 30},
    {"key": "section_name", "label": "Section", "type": "text", "width": 15},
    {"key": "weight", "label": "Weight", "type": "number", "width": 9},
    {"key": "verdict_name", "label": "Verdict", "type": "text", "width": 12},
    {"key": "change", "label": "What changed", "type": "text", "width": 40},
    {"key": "draft_text", "label": "Draft text", "type": "text", "width": 55},
    {"key": "final_text", "label": "Final contract text", "type": "text", "width": 55},
    {"key": "decided_by", "label": "Decided by", "type": "text", "width": 14},
    {"key": "reason", "label": "Reason", "type": "text", "width": 45},
    {"key": "draft_parts_text", "label": "Draft parts", "type": "text", "width": 14,
     "hidden": True},
]
SUMMARY_COLUMNS = [
    {"key": "item", "label": "Item", "type": "text", "width": 34},
    {"key": "value", "label": "Value", "type": "text", "width": 80},
]


def build_document(result: NegotiationResult, *, review, final_file: str, model: str | None,
                   config: NegotiationConfig, created: str | None = None) -> dict:
    """The negotiation report as a JSON document (the same sheet layout as the review
    report, so excel_report.write_workbook turns it into a workbook)."""
    rows = []
    for r in result.clauses:
        rows.append({"clause": r.clause, "section": r.section,
                     "section_name": section_name(r.section),
                     "weight": r.weight, "verdict": r.verdict,
                     "verdict_name": VERDICT_NAMES[r.verdict], "change": r.change,
                     "draft_text": r.draft_text, "final_text": r.final_text,
                     "similarity": None if r.similarity is None else round(r.similarity, 4),
                     "decided_by": r.decided_by, "reason": r.reason,
                     "draft_parts": r.draft_parts,
                     "draft_parts_text": ", ".join(r.draft_parts)})
    changed = [r for r in result.clauses if r.is_change]
    summary = [
        {"item": "Acceptance score", "value": f"{result.score} / 100"},
        {"item": "How it is calculated",
         "value": f"100 x (1 - {result.changed_weight:g} / {result.total_weight:g}): weighted "
                  "clauses with proposed changes out of all weighted clauses"},
        {"item": "Clauses compared", "value": str(len(result.clauses))},
        {"item": "Clauses with proposed changes",
         "value": f"{len(changed)} ({sum(r.verdict == 'changed' for r in changed)} changed, "
                  f"{sum(r.verdict == 'deleted' for r in changed)} deleted, "
                  f"{sum(r.verdict == 'added' for r in changed)} added)"}]
    for s, v in result.by_section.items():
        summary.append({"item": f"{SECTION_NAMES[Section(s)]} (weight {v['weight']:g})",
                        "value": f"{v['changed']} of {v['clauses']} clause(s) changed"})
    edits = result.fixed_edits
    summary.append({"item": "Fixed sections 1 and 6 (not scored)",
                    "value": ("edited: " + "; ".join(f"{r.clause} ({r.verdict})" for r in edits))
                    if edits else "unchanged"})
    summary += [{"item": "Final contract", "value": final_file},
                {"item": "Draft", "value": f"{review.draft_file} (review {review.review_id})"},
                {"item": "Judged by", "value": model or "-"}]
    legend = ["The more clauses with proposed changes, the lower the score; changes in "
              "service terms weigh most. The final contract is compared with the original "
              "draft, so manual edits in Word count too.",
              "Clauses are matched to the draft by meaning; the LLM decides whether a "
              "matched clause was changed."]
    return {
        "schema": "contract-review/negotiation-1",
        "created": created or datetime.now().isoformat(timespec="seconds"),
        "review_id": review.review_id, "final_contract": final_file,
        "draft_file": review.draft_file,
        "score": {"value": result.score, "changed_weight": result.changed_weight,
                  "total_weight": result.total_weight, "by_section": result.by_section},
        "settings": {"weights": {s.value: w for s, w in config.weights.items()},
                     "match_min": config.match_min, "pair_min": config.pair_min,
                     "model": model},
        "sheets": [
            {"id": "summary", "name": "Summary", "kind": "summary",
             "title": f"Negotiation score: {result.score} / 100", "legend": legend,
             "columns": SUMMARY_COLUMNS, "rows": summary},
            {"id": "clauses", "name": "Clauses", "kind": "clauses",
             "title": "Every clause of the draft and the final contract, compared",
             "legend": legend, "columns": CLAUSE_COLUMNS, "rows": rows}],
    }


# ---------- command line ----------

def _pick_review(final: Path, reviews: list) -> str:
    """The review of the draft this contract was written from: the final contract's name
    starts with the draft's name. Several reviews of one draft: --review-id decides."""
    if not reviews:
        raise ValueError("the draft store is empty: run the review first")
    mine = [r for r in reviews if final.stem.startswith(Path(r.draft_file).stem + "_")]
    if len(mine) == 1:
        return mine[0].review_id
    if len(reviews) == 1 and not mine:
        return reviews[0].review_id
    listed = "\n".join(f"  {r.review_id}   ({r.draft_file}, {r.created})"
                       for r in (mine or reviews))
    raise ValueError("cannot tell which review this contract belongs to - pass "
                     f"--review-id, one of:\n{listed}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m contract_review.agents.negotiation_agent",
        description="Score how likely the final contract is to be accepted.")
    parser.add_argument("final", nargs="?", type=Path,
                        help="the final contract as sent (.docx, also edited by hand)")
    parser.add_argument("--review-id", help="the review of its draft (see --list-reviews)")
    parser.add_argument("--list-reviews", action="store_true",
                        help="list the reviews kept in the draft store")
    parser.add_argument("--delete-review", metavar="REVIEW_ID",
                        help="remove a review's draft vectors from the draft store")
    parser.add_argument("--out-dir", type=Path,
                        help="folder for the output (default: the final contract's folder)")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)
    if not (args.final or args.list_reviews or args.delete_review):
        parser.error("give the final contract, --list-reviews or --delete-review")
    if args.final and not args.final.is_file():
        parser.error(f"final contract not found: {args.final}")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    from contract_review.agents.report_agent import report_format
    from contract_review.pipeline.draft_store import DraftStore, DraftStoreConfig, StoreError
    from contract_review.pipeline.embed import EmbedConfig, Embedder

    comparer = None
    if args.final:                                     # fail early, before the slow parts
        from contract_review.retrieval.compare import ClauseComparer, CompareError, LLMConfig
        try:
            fmt = report_format(args.env_file)
            config = NegotiationConfig.from_env(args.env_file)
            comparer = ClauseComparer(LLMConfig.from_env(args.env_file))
        except (CompareError, ValueError) as exc:
            print(f"Cannot start: {exc}", file=sys.stderr)
            return 1

    embedder = Embedder(EmbedConfig.from_env(args.env_file))
    store_config = DraftStoreConfig.from_env(args.env_file)
    try:
        store = DraftStore.for_embedder(store_config, embedder)
    except StoreError as exc:
        print(f"Draft store not available: {exc}", file=sys.stderr)
        return 1
    with store:
        if args.list_reviews:
            reviews = store.reviews()
            print(f"{len(reviews)} review(s) in {store_config.path}:")
            for r in reviews:
                print(f"  {r.review_id}   {r.draft_file}, {r.parts} part(s), {r.created}")
            if not args.final and not args.delete_review:
                return 0
        if args.delete_review:
            n = store.delete_review(args.delete_review)
            print(f"Removed {n} part(s) of review {args.delete_review}." if n else
                  f"No review {args.delete_review} in {store_config.path}.")
            if not args.final:
                return 0 if n else 1
        try:
            review_id = args.review_id or _pick_review(args.final, store.reviews())
            review, draft = store.load_review(review_id)
        except (StoreError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

    from contract_review.pipeline.chunk import ChunkConfig
    agent = NegotiationAgent(comparer, config)
    print(f"Comparing {args.final.name} with the draft of review {review_id} "
          f"({len(draft)} part(s)) ...")
    final = agent.final_parts(args.final, embedder,
                              chunk_config=ChunkConfig.from_env(args.env_file))
    pairs = agent.match(draft, final)
    print(f"{len(pairs)} clause(s) matched by meaning; {comparer.config.model} judges the "
          "ones that differ ...")
    result = agent.score(agent.judge(pairs))

    from contract_review.agents.report_agent import FORMATS
    from contract_review.retrieval.compare import write_usage_csv
    from contract_review.retrieval.excel_report import write_workbook
    from contract_review.retrieval.report_document import save_json
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    out_dir = args.out_dir or args.final.parent
    doc = build_document(result, review=review, final_file=args.final.name,
                         model=comparer.config.model, config=config)
    report = out_dir / f"{args.final.stem}_negotiation_{stamp}{FORMATS[fmt]}"
    (write_workbook if fmt == "excel" else save_json)(doc, report)

    print(f"\nAcceptance score: {result.score} / 100")
    for s, v in result.by_section.items():
        print(f"  {SECTION_NAMES[Section(s)]:<15} {v['changed']} of {v['clauses']} clause(s) "
              f"changed (weight {v['weight']:g})")
    for r in result.fixed_edits:
        print(f"  Note: {r.clause} was {r.verdict} in a fixed section (not scored).")
    failed = sum(r.decided_by == "LLM failed" for r in result.clauses)
    if failed:
        print(f"  {failed} clause(s) could not be judged and count as changed - check them.")
    print(f"\nReport:            {report.resolve()}")
    if comparer.calls or comparer.call_log:    # also when every call failed
        usage = write_usage_csv(comparer.call_log,
                                out_dir / f"{args.final.stem}_negotiation_usage_{stamp}.csv")
        cost = comparer.estimated_cost_usd
        print(f"AI usage:          {comparer.config.model}, {comparer.calls} call(s), "
              f"{comparer.input_tokens:,} input / {comparer.output_tokens:,} output tokens"
              + (f", about ${cost:.2f}" if cost is not None else ""))
        print(f"Usage per call:    {usage.resolve()}")
        from contract_review.retrieval.compare import failure_report
        for line in failure_report(comparer.call_log):
            print(line, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
