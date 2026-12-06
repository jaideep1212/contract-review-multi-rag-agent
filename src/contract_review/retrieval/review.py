"""review.py - review a contract draft against the knowledge base.

    python -m contract_review.retrieval.review drafts\\new_contract.pdf
        -> reports\\new_contract_retrieval_<date-time>.txt   what the search found per clause
    python -m contract_review.retrieval.review drafts\\new_contract.pdf --llm
        -> the same file, plus
           reports\\new_contract_report_<date-time>.txt      the final report (AI model)
    options: --out-dir reports  --json  --print  --section service  --top-k 3  --min-score 0.5

Two files, on purpose:
  retrieval results   produced without any AI: for every clause of the draft, the most similar
                      passages in the knowledge base, with the similarity in words
                      (very close / close / partial / no real match) and a verdict. This is
                      the evidence; anyone can check it.
  final report        only with --llm: the AI model (LLM_MODEL) compares each clause with its
                      passages (compare.py, quotes verified by code) and writes the summaries
                      (report.py). It refers to the retrieval file as its evidence.

The limits between the similarity words are settings (REVIEW_*_SCORE in .env).
The draft is processed in memory only; the files above are all that is written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from contract_review.common.models import DocType, Section
from contract_review.pipeline.classify import render_sections

__all__ = ["Bands", "main", "output_paths", "render_retrieval", "to_json"]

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
WIDTH = 100                          # line width of the text report
PASSAGE_CHARS = 500                  # longest knowledge-base passage shown
REPORTS_DIR = Path("reports")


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
                       "numbers, deadlines and limits are the same",
                       "Well supported"),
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
    """Similarity limits: >= strong very close, >= close close, >= weak partial, else none."""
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


def _verdict_key(match, bands: Bands) -> str:
    return bands.band(match.best_score).key


# ---------- Shaping the result ----------

def _teams(review, only: Section | None = None):
    groups = review.by_section()
    return [(s, groups[s]) for s in TEAM_ORDER if s in groups and (only is None or s == only)]


def _counts(matches, bands: Bands) -> dict[str, int]:
    out = dict.fromkeys(BANDS, 0)
    for m in matches:
        out[_verdict_key(m, bands)] += 1
    return out


def _team_sentence(matches, bands: Bands) -> str:
    c, n = _counts(matches, bands), len(matches)
    well = c["very_close"] + c["close"]
    parts = [f"{well} well supported"]
    if c["close"]:
        parts[-1] += f" ({c['close']} with details to check)"
    parts += [f"{c['partial']} partly supported", f"{c['none']} not supported"]
    return f"{n} clause{'s' if n != 1 else ''}: " + ", ".join(parts) + "."


def _clause_name(match) -> str:
    m = match.draft.metadata
    if m.clause_id:
        name = f"Clause {m.clause_id}"
        if m.heading_path:
            title = m.heading_path[-1]
            title = title.split(" ", 1)[1] if title.split(" ", 1)[0] == m.clause_id \
                and " " in title else title
            name += f" - {title}"
    else:
        name = m.heading_path[-1] if m.heading_path else "Unnumbered text"
    if m.element_type.value == "table_row":
        name += " (one row of a table)"
    return name


def _where(hit) -> str:
    m = hit.chunk.metadata
    parts = [m.source_file]
    if m.page_number:
        parts.append(f"page {m.page_number}")
    if m.clause_id:
        parts.append(f"clause {m.clause_id}")
    elif m.heading_path:
        parts.append(f"section \"{m.heading_path[-1]}\"")
    return ", ".join(parts) + f" ({DOC_TYPE_NAMES.get(m.doc_type, m.doc_type.value)})"


def _passage(text: str, limit: int = PASSAGE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---------- Text report ----------

def _wrap(text: str, indent: str, sub: str | None = None, width: int = WIDTH) -> list[str]:
    return textwrap.wrap(text, width=width, initial_indent=indent,
                         subsequent_indent=indent if sub is None else sub) or [indent]


def _how_to_read(bands: Bands) -> list[str]:
    return [
        "HOW TO READ THIS REPORT",
        "-" * WIDTH,
        *_wrap("Each clause of the draft contract was compared with the documents in the "
               "knowledge base (earlier contracts, technical documents, review comments). "
               "Below every clause you find the passages from the knowledge base that are "
               "closest in meaning, best first, with a description of how close they are:", ""),
        "",
        f"  Very close match  (similarity {bands.strong:.2f} or more)",
        *_wrap(BANDS["very_close"].meaning[0].upper() + BANDS["very_close"].meaning[1:] + ".",
               "      "),
        f"  Close match       ({bands.close:.2f} to {bands.strong:.2f})",
        *_wrap(BANDS["close"].meaning[0].upper() + BANDS["close"].meaning[1:] + ".", "      "),
        f"  Partial match     ({bands.weak:.2f} to {bands.close:.2f})",
        *_wrap(BANDS["partial"].meaning[0].upper() + BANDS["partial"].meaning[1:] + ".",
               "      "),
        f"  No real match     (below {bands.weak:.2f})",
        *_wrap(BANDS["none"].meaning[0].upper() + BANDS["none"].meaning[1:] + ".", "      "),
        "",
        *_wrap("Each clause gets a verdict from its best match: WELL SUPPORTED, PARTLY "
               "SUPPORTED or NOT SUPPORTED by the knowledge base. Clauses that are not or only "
               "partly supported have nothing (or little) to compare against - review those "
               "first.", ""),
        "",
        *_wrap("Important: a match means the knowledge base talks about the SAME THING as the "
               "clause. It does not mean Vestas already agrees to the clause: the search "
               "compares meaning and wording, and it cannot see that, for example, \"within "
               "one hour\" and \"within two hours\" differ. Always compare numbers, deadlines "
               "and limits yourself. The similarity number (0 to 1) is shown only for "
               "reference; it is not a percentage or a probability.", ""),
    ]


def _agents(review) -> list[str]:
    """Who did what: the master agent's steps and each section agent's share."""
    runs, t = getattr(review, "agent_runs", None), getattr(review, "timings", None) or {}
    if not runs:
        return []
    steps = ", ".join(f"{label} {t[key]:.1f} s" for key, label in (
        ("parse", "parse"), ("chunk_and_embed", "chunk + embed"),
        ("search_and_classify", "search + classify"))
        if key in t)
    out = ["AGENTS", "-" * WIDTH, f"  Master agent: {steps}" if steps else "  Master agent"]
    for r in runs:
        out.append(f"  {r.agent}: {r.clauses} clause part(s), {r.seconds:.2f} s")
    if "section_agents" in t:
        out.append(f"  The section agents ran in parallel: {t['section_agents']:.2f} s in all.")
    return out + [""]


def render_retrieval(review, *, bands: Bands | None = None, only: Section | None = None,
                     created: datetime | None = None, report_file: str | None = None,
                     general_below: float = 0.60) -> str:
    """The retrieval results: no AI involved. report_file: the final report, if written."""
    bands = bands or Bands()
    created = created or datetime.now()
    rule = "=" * WIDTH
    out = [rule, "CONTRACT DRAFT REVIEW - RETRIEVAL RESULTS", rule,
           f"Draft:    {review.source_file}",
           f"Created:  {created:%Y-%m-%d %H:%M}",
           f"Run:      {review.run_id}"]
    out += _wrap("This file lists what the search found in the knowledge base for every clause "
                 "of the draft. No AI model was used to write it.", "")
    if report_file:
        out += _wrap(f"The final report, written from these results, is {report_file}.", "")
    out.append("")
    out += _agents(review)
    out += _how_to_read(bands)
    if getattr(review, "sections", None):
        out += [""] + render_sections(review.sections, TEAM_NAMES, general_below, WIDTH)
    out += ["", "SUMMARY BY TEAM", "-" * WIDTH]
    for s, matches in _teams(review, only):
        out += _wrap(f"{TEAM_NAMES[s]}: {_team_sentence(matches, bands)}", "  ")
    for key, title in (("none", "NOT FOUND IN THE KNOWLEDGE BASE (no real match)"),
                       ("partial", "ONLY PARTLY FOUND (partial match at best)")):
        found = [(s, m) for s, ms in _teams(review, only) for m in ms
                 if _verdict_key(m, bands) == key]
        out += ["", title, "-" * WIDTH]
        if not found:
            out.append("  None.")
        for s, m in found:
            out += _wrap(f"- {TEAM_NAMES[s]}: {_clause_name(m)}: "
                         f"\"{_passage(m.draft.text, 160)}\"", "  ", "    ")

    for s, matches in _teams(review, only):
        out += ["", rule, TEAM_NAMES[s].upper(), rule]
        for m in matches:
            band = bands.band(m.best_score)
            out += ["", _clause_name(m), "-" * len(_clause_name(m)),
                    f"Verdict: {band.verdict.upper()}", "", "The draft says:"]
            out += _wrap(" ".join(m.draft.text.split()), "    ")
            if not m.hits:
                out += ["", "The knowledge base: nothing related was found."]
                continue
            out += ["", "Closest passages in the knowledge base:"]
            for i, h in enumerate(m.hits, start=1):
                hb = bands.band(h.score)
                out += [""] + _wrap(f"{i}. {hb.match} (similarity {h.score:.2f}) - "
                                    f"{hb.meaning}", "  ", "     ")
                out += _wrap(f"From: {_where(h)}", "     ")
                out += _wrap(_passage(h.chunk.text), "     | ")
    if review.warnings:
        out += ["", rule, "NOTES FROM READING THE DRAFT", rule]
        out += [line for w in review.warnings for line in _wrap(f"- {w}", "  ")]
    return "\n".join(out) + "\n"


# ---------- JSON (for other tools) ----------

def _chunk_json(chunk) -> dict:
    return {"text": chunk.text, **chunk.metadata.model_dump(mode="json")}


def _ai_for(match, assessments):
    return assessments.get(match.draft.metadata.chunk_id) if assessments else None


def _ai_json(a) -> dict | None:
    if a is None:
        return None
    return {"status": a.status, "label": a.label, "summary": a.summary, "model": a.model,
            "differences": [d.model_dump() for d in a.differences],
            "evidence": [q.model_dump() for q in a.evidence], "notes": a.notes}


def to_json(review, *, bands: Bands | None = None, only: Section | None = None,
            assessments: dict | None = None) -> str:
    bands = bands or Bands()
    data = {
        "draft": review.source_file, "draft_id": review.doc_id, "run_id": review.run_id,
        "bands": {"strong": bands.strong, "close": bands.close, "weak": bands.weak},
        "warnings": review.warnings,
        "sections": [{"clause": d.title, "section": d.section.value,
                      "confidence": round(d.confidence, 4),
                      "best_team": d.best.value if d.best else None,
                      "votes": {k.value: round(v, 4) for k, v in d.shares.items()},
                      "nothing_close_enough": round(d.unmatched, 4), "reason": d.reason,
                      "parts_elsewhere": [{"chunk_id": c, "team": t.value,
                                           "confidence": round(x, 4)}
                                          for c, t, x in d.stray_parts]}
                     for d in getattr(review, "sections", [])],
        "summary": [{"team": s.value, "clauses": len(ms), **_counts(ms, bands)}
                    for s, ms in _teams(review, only)],
        "teams": [{"team": s.value, "clauses": [
            {"draft": _chunk_json(m.draft), "best_score": m.best_score,
             "verdict": bands.band(m.best_score).verdict,
             "ai": _ai_json(_ai_for(m, assessments)),
             "matches": [{"score": h.score, "match": bands.band(h.score).match,
                          "meaning": bands.band(h.score).meaning, **_chunk_json(h.chunk)}
                         for h in m.hits]}
            for m in ms]} for s, ms in _teams(review, only)],
    }
    return json.dumps(data, indent=1, ensure_ascii=False)


# ---------- Command line ----------

def output_paths(draft: Path, out_dir: Path, now: datetime | None = None) -> dict[str, Path]:
    """Matching names with one time stamp: _retrieval_<t>.txt, _report_<t>.txt,
    _report_<t>.xlsx, _llm_usage_<t>.csv, _review_<t>.json"""
    stamp = f"{(now or datetime.now()):%Y%m%d-%H%M%S}"
    return {"retrieval": out_dir / f"{draft.stem}_retrieval_{stamp}.txt",
            "report": out_dir / f"{draft.stem}_report_{stamp}.txt",
            "excel": out_dir / f"{draft.stem}_report_{stamp}.xlsx",
            "usage": out_dir / f"{draft.stem}_llm_usage_{stamp}.csv",
            "json": out_dir / f"{draft.stem}_review_{stamp}.json"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.retrieval.review",
                                     description="Review a contract draft against the "
                                                 "knowledge base.")
    parser.add_argument("draft", help="the draft file (PDF, Word, ...)")
    parser.add_argument("--llm", action="store_true",
                        help="also write the final report with the AI model in LLM_MODEL "
                             "(sends the clauses and their passages to that provider's API; "
                             "needs OPENAI_API_KEY or ANTHROPIC_API_KEY)")
    parser.add_argument("--out-dir", default=str(REPORTS_DIR),
                        help="folder for the output files (default: reports)")
    parser.add_argument("--json", action="store_true", help="also write everything as JSON")
    parser.add_argument("--print", action="store_true", dest="show",
                        help="also print the retrieval results on screen")
    parser.add_argument("--section", choices=[s.value for s in Section], help="one team only")
    parser.add_argument("--top-k", type=int, help="passages per clause (default RETRIEVE_TOP_K)")
    parser.add_argument("--min-score", type=float, help="leave out passages below this score")
    parser.add_argument("--contract-id", help="the draft's contract id")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)

    draft = Path(args.draft)
    if not draft.is_file():
        parser.error(f"draft not found: {draft}")
    paths = output_paths(draft, Path(args.out_dir))

    from dataclasses import replace

    from contract_review.agents.master_agent import MasterAgent
    from contract_review.pipeline.chunk import ChunkConfig
    from contract_review.pipeline.classify import ClassifyConfig
    from contract_review.pipeline.embed import EmbedConfig, Embedder
    from contract_review.pipeline.retrieve import RetrieveConfig
    from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig

    config = RetrieveConfig.from_env(args.env_file)
    if args.top_k is not None:
        config = replace(config, top_k=args.top_k)
    if args.min_score is not None:
        config = replace(config, min_score=args.min_score)
    bands = Bands.from_env(args.env_file)
    classify_config = ClassifyConfig.from_env(args.env_file)
    only = Section(args.section) if args.section else None

    comparer = overview_comparer = None
    if args.llm:                                       # fail early, before the slow parts
        from contract_review.retrieval.compare import ClauseComparer, CompareError, LLMConfig
        try:
            llm = LLMConfig.from_env(args.env_file)
            comparer = ClauseComparer(llm.for_comparison())     # LLM_COMPARE_MODEL
            overview_comparer = comparer if comparer.config.model == llm.model \
                else ClauseComparer(llm)                         # LLM_MODEL
        except CompareError as exc:
            print(f"Final report not possible: {exc}", file=sys.stderr)
            return 1

    embedder = Embedder(EmbedConfig.from_env(args.env_file))
    with VectorStore.for_embedder(VectorStoreConfig.from_env(args.env_file), embedder) as store:
        if store.count() == 0:
            print("The knowledge base is empty: run python -m contract_review.ingestion.ingest "
                  "first.", file=sys.stderr)
            return 1
        master = MasterAgent(store, embedder, config=config,
                             chunk_config=ChunkConfig.from_env(args.env_file),
                             classify_config=classify_config)
        review = master.review_draft(draft, contract_id=args.contract_id)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = paths["report"].name if comparer is not None else None
    retrieval_text = render_retrieval(review, bands=bands, only=only, report_file=report_file,
                                      general_below=classify_config.general_below)
    paths["retrieval"].write_text(retrieval_text, encoding="utf-8")

    assessments = advice = None
    _utf8_stdout()
    from contract_review.agents.report_agent import ReportAgent
    agent = ReportAgent(comparer, team_names=TEAM_NAMES, team_order=TEAM_ORDER,
                        clause_name=_clause_name, where=_where,
                        general_below=classify_config.general_below,
                        overview_comparer=overview_comparer, bands=bands)
    if comparer is not None:
        teams = _teams(review, only)
        print(f"Final report: the report agent compares "
              f"{sum(len(ms) for _, ms in teams)} clause part(s) with {comparer.config.model} ...")
        result = agent.write(review, teams, retrieval_file=paths["retrieval"].name)
        assessments, usage, advice = result.assessments, result.usage, result.advice
        paths["report"].write_text(result.text, encoding="utf-8")
        from contract_review.retrieval.compare import write_usage_csv
        comparers = [comparer] if overview_comparer is comparer \
            else [comparer, overview_comparer]
        write_usage_csv([r for c in comparers for r in c.call_log], paths["usage"])
    agent.write_excel(review, paths["excel"], assessments=assessments, advice=advice)
    if args.json:
        paths["json"].write_text(to_json(review, bands=bands, only=only,
                                         assessments=assessments), encoding="utf-8")

    if args.show:
        print(retrieval_text)
    print(f"Review of {review.source_file}")
    for s, ms in _teams(review, only):
        print(f"  {TEAM_NAMES[s]}: {_team_sentence(ms, bands)}")
    print(f"\nRetrieval results: {paths['retrieval'].resolve()}")
    print(f"Excel workbook:    {paths['excel'].resolve()}")
    if comparer is not None:
        print(f"Final report:      {paths['report'].resolve()}")
        print(f"AI usage:          {usage}")
        print(f"Usage per call:    {paths['usage'].resolve()}")
    if args.json:
        print(f"JSON:              {paths['json'].resolve()}")
    return 0


def _utf8_stdout() -> None:
    """Characters like ≥ must not crash output redirected to a file on Windows."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


if __name__ == "__main__":
    sys.exit(main())
