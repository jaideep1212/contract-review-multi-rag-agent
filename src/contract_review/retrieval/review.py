"""review.py - review a contract draft against the knowledge base.

    python -m contract_review.retrieval.review drafts\\new_contract.pdf
        -> reports\\new_contract_report_<date-time>.xlsx     REPORT_FORMAT=excel in .env
        -> reports\\new_contract_report_<date-time>.json     REPORT_FORMAT=json
        -> reports\\new_contract_llm_usage_<date-time>.csv   tokens of every AI call
    the AI compares every part with its passages (verdict, explanation, suggestion) by
    default; --nollm leaves the AI out (no API calls, no AI columns, no usage CSV)
    other options: --out-dir reports  --section service  --top-k 3  --min-score 0.5

The report is built first as one JSON document (report_document.py): four sheets - Legal,
Manufacturing, Service and Sustainability - one row per draft part, with the
closest knowledge-base passages, their scores, the AI's verdict and suggestion and the
fields the reviewer fills in. REPORT_FORMAT in .env decides how it is saved: the document
itself (json), or converted to a workbook (excel, the default).

The draft is processed in memory only; the report (and the token CSV) is all that is written.

Next step: the reviewer fills in Instructions in the workbook, then
    python -m contract_review.retrieval.final_contract reports\\new_contract_report_<t>.xlsx
writes the final contract (final_contract.py).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from contract_review.common.models import Section
from contract_review.retrieval.report_document import (  # noqa: F401  (also used by tests)
    BANDS,
    DOC_TYPE_NAMES,
    TEAM_NAMES,
    TEAM_ORDER,
    Band,
    Bands,
)
from contract_review.retrieval.report_document import clause_name as _clause_name  # noqa: F401
from contract_review.retrieval.report_document import source_label as _where  # noqa: F401

__all__ = ["Bands", "main", "output_paths"]

REPORTS_DIR = Path("reports")


def _teams(review, only: Section | None = None):
    groups = review.by_section()
    return [(s, groups[s]) for s in TEAM_ORDER if s in groups and (only is None or s == only)]


def _team_sentence(matches, bands: Bands) -> str:
    c = {k: 0 for k in BANDS}
    for m in matches:
        c[bands.band(m.best_score).key] += 1
    n, well = len(matches), c["very_close"] + c["close"]
    parts = [f"{well} well supported"]
    if c["close"]:
        parts[-1] += f" ({c['close']} with details to check)"
    parts += [f"{c['partial']} partly supported", f"{c['none']} not supported"]
    return f"{n} clause{'s' if n != 1 else ''}: " + ", ".join(parts) + "."


# ---------- Command line ----------

def output_paths(draft: Path, out_dir: Path, now: datetime | None = None,
                 fmt: str = "excel") -> dict[str, Path]:
    """Matching names with one time stamp: _report_<t>.xlsx or .json, _llm_usage_<t>.csv"""
    from contract_review.agents.report_agent import FORMATS
    stamp = f"{(now or datetime.now()):%Y%m%d-%H%M%S}"
    return {"report": out_dir / f"{draft.stem}_report_{stamp}{FORMATS[fmt]}",
            "usage": out_dir / f"{draft.stem}_llm_usage_{stamp}.csv"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.retrieval.review",
                                     description="Review a contract draft against the "
                                                 "knowledge base.")
    parser.add_argument("draft", help="the draft file (PDF, Word, ...)")
    parser.add_argument("--nollm", action="store_true",
                        help="no AI: leave out the AI's verdicts and suggestions (by default "
                             "the clauses and their passages go to the API of LLM_MODEL, "
                             "which needs OPENAI_API_KEY or ANTHROPIC_API_KEY)")
    parser.add_argument("--out-dir", default=str(REPORTS_DIR),
                        help="folder for the output files (default: reports)")
    parser.add_argument("--section", choices=[s.value for s in Section], help="one team only")
    parser.add_argument("--top-k", type=int, help="passages per clause (default RETRIEVE_TOP_K)")
    parser.add_argument("--min-score", type=float, help="leave out passages below this score")
    parser.add_argument("--contract-id", help="the draft's contract id")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)

    draft = Path(args.draft)
    if not draft.is_file():
        parser.error(f"draft not found: {draft}")
    from contract_review.agents.report_agent import report_format
    try:
        fmt = report_format(args.env_file)
    except ValueError as exc:
        parser.error(str(exc))
    from contract_review.pipeline.draft_store import new_review_id
    now = datetime.now()
    paths = output_paths(draft, Path(args.out_dir), now, fmt=fmt)
    review_id = new_review_id(draft, now)          # links the report and the stored vectors

    from dataclasses import replace

    from contract_review.agents.master_agent import MasterAgent
    from contract_review.pipeline.chunk import ChunkConfig
    from contract_review.pipeline.classify import ClassifyConfig
    from contract_review.pipeline.embed import EmbedConfig, Embedder
    from contract_review.pipeline.retrieve import RetrieveConfig
    from contract_review.pipeline.template import TemplateConfig
    from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig

    config = RetrieveConfig.from_env(args.env_file)
    if args.top_k is not None:
        config = replace(config, top_k=args.top_k)
    if args.min_score is not None:
        config = replace(config, min_score=args.min_score)
    bands = Bands.from_env(args.env_file)
    classify_config = ClassifyConfig.from_env(args.env_file)
    try:
        template = TemplateConfig.from_env(args.env_file)       # SECTION_ROUTING, TEMPLATE_*
    except ValueError as exc:
        parser.error(str(exc))
    only = Section(args.section) if args.section else None

    comparer = overview_comparer = None
    if not args.nollm:                                 # fail early, before the slow parts
        from contract_review.retrieval.compare import ClauseComparer, CompareError, LLMConfig
        try:
            llm = LLMConfig.from_env(args.env_file)
            comparer = ClauseComparer(llm.for_comparison())     # LLM_COMPARE_MODEL
            overview_comparer = comparer if comparer.config.model == llm.model \
                else ClauseComparer(llm)                         # LLM_MODEL
        except CompareError as exc:
            print(f"AI steps not possible: {exc}. Run with --nollm for a report without "
                  "the AI columns.", file=sys.stderr)
            return 1

    embedder = Embedder(EmbedConfig.from_env(args.env_file))
    with VectorStore.for_embedder(VectorStoreConfig.from_env(args.env_file), embedder) as store:
        if store.count() == 0:
            print("The knowledge base is empty: run python -m contract_review.ingestion.ingest "
                  "first.", file=sys.stderr)
            return 1
        master = MasterAgent(store, embedder, config=config,
                             chunk_config=ChunkConfig.from_env(args.env_file),
                             classify_config=classify_config, template=template)
        review = master.review_draft(draft, contract_id=args.contract_id)

    _utf8_stdout()
    from contract_review.agents.report_agent import ReportAgent
    from contract_review.retrieval.final_contract import instructions_required_below
    agent = ReportAgent(comparer, bands=bands, general_below=classify_config.general_below,
                        instructions_below=instructions_required_below(args.env_file),
                        overview_comparer=overview_comparer)
    ai = None
    if comparer is not None:
        teams = _teams(review, only)
        parts = [m for _, ms in teams for m in ms]
        print(f"The report agent compares {len(parts)} part(s) in "
              f"{comparer.calls_needed(parts)} clause call(s) + 1 overview call with "
              f"{comparer.config.model} ...")
        ai = agent.assess(review, teams)
        from contract_review.retrieval.compare import write_usage_csv
        comparers = [comparer] if overview_comparer is comparer \
            else [comparer, overview_comparer]
        write_usage_csv([r for c in comparers for r in c.call_log], paths["usage"])
    doc = agent.document(review, ai, only=only)          # the report, first as JSON
    doc["review_id"] = review_id
    agent.save(doc, paths["report"], fmt)
    stored = _remember(master, review, doc, embedder, draft, review_id, paths["report"],
                       args.env_file)

    print(f"Review of {review.source_file}")
    print(f"  {_filing_sentence(review, template)}")
    for s, ms in _teams(review, only):
        print(f"  {TEAM_NAMES[s]}: {_team_sentence(ms, bands)}")
    label = {"excel": "Report (Excel):", "json": "Report (JSON):"}[fmt]
    print(f"\n{label:<19}{paths['report'].resolve()}")
    if stored:
        print(f"Draft vectors:     {stored} (review id {review_id}) - kept for the "
              "negotiation agent")
    if ai is not None:
        print(f"AI usage:          {ai.usage}")
        print(f"Usage per call:    {paths['usage'].resolve()}")
        for line in ai.failures:
            print(line, file=sys.stderr)
        if ai.all_failed:
            return 1                       # the report exists, but without any AI results
    return 0


def _filing_sentence(review, template) -> str:
    how = ("Sections filed by the contract template's headings"
           if template.routing == "template" else "Sections filed by meaning (contextual)")
    numbers = template.fixed_numbers
    if not numbers:
        return how + "."
    heads = " and ".join(", ".join(numbers).rsplit(", ", 1))
    return (f"{how}; heading{'s' if len(numbers) > 1 else ''} {heads} copied into the final "
            f"contract as {'they are' if len(numbers) > 1 else 'it is'} "
            f"({len(review.fixed)} part(s), not in the report).")


def _remember(master, review, doc, embedder, draft: Path, review_id: str, report: Path,
              env_file) -> str | None:
    """The master agent keeps the draft's vectors in the draft store (DRAFT_STORE_PATH) for
    the negotiation agent. A store that cannot be opened does not stop the review."""
    from contract_review.pipeline.draft_store import DraftStore, DraftStoreConfig, StoreError
    config = DraftStoreConfig.from_env(env_file)
    if not config.enabled:
        return None
    try:
        with DraftStore.for_embedder(config, embedder) as store:
            n = master.remember_draft(review, doc, store, review_id=review_id,
                                      draft_path=draft, report_file=report.name)
    except StoreError as exc:
        print(f"Draft vectors not kept: {exc}", file=sys.stderr)
        return None
    return f"{n} part(s) in {config.path}"


def _utf8_stdout() -> None:
    """Characters like ≥ must not crash output redirected to a file on Windows."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


if __name__ == "__main__":
    sys.exit(main())
