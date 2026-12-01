"""inspect_chunks.py - look at the chunks the ingestion stored, section by section.

    python -m contract_review.ingestion.inspect_chunks                    # "general" chunks
    python -m contract_review.ingestion.inspect_chunks --section legal
    python -m contract_review.ingestion.inspect_chunks --section all --csv

Reads the vector store exactly as the ingestion left it (no re-parsing, no embedding model,
nothing changed). Writes a text file for reading and, with --csv, a sheet for marking each
chunk's correct section. The vector store folder must not be in use by another program
(Qdrant local mode allows one process at a time).

How a knowledge-base chunk gets its section (pipeline/chunk.py, first rule that applies):
  1. document_mapping   - the folder's manifest gives the section (the whole file)
  2. heading_rule       - a heading above the text contains a section keyword
  3. clause_number_rule - the clause number belongs to a known template section
  4. default_general    - none of the above: the chunk is "general"
"general" chunks are compared with every section during a review, never left out.
"""
from __future__ import annotations

import argparse
import csv
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from contract_review.common.models import Chunk, Section

__all__ = ["main", "render_chunks", "render_overview", "write_csv"]

WIDTH = 100
METHOD_TEXT = {
    "document_mapping": "the folder's manifest decided",
    "heading_rule": "a heading word decided",
    "clause_number_rule": "the clause number decided",
    "llm_fallback": "an AI model decided",
    "default_general": "no rule applied, so general",
}


def render_overview(chunks: list[Chunk]) -> list[str]:
    """Chunks per section, how many files, and which rule put them there."""
    by_section: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_section[c.metadata.section.value].append(c)
    out = [f"{'Section':<16}{'Chunks':>8}{'Files':>8}   Decided by", "-" * WIDTH]
    for section in [s.value for s in Section]:
        mine = by_section.get(section, [])
        methods = Counter(c.metadata.classification_method.value for c in mine)
        how = ", ".join(f"{n} {m}" for m, n in methods.most_common()) or "-"
        files = len({c.metadata.source_file for c in mine})
        out.append(f"{section:<16}{len(mine):>8}{files:>8}   {how}")
    out.append(f"{'total':<16}{len(chunks):>8}{len({c.metadata.source_file for c in chunks}):>8}")
    return out


def _wrap(text: str, indent: str) -> list[str]:
    lines = []
    for para in text.splitlines() or [""]:
        lines += textwrap.wrap(para, WIDTH, initial_indent=indent,
                               subsequent_indent=indent) or [indent.rstrip()]
    return lines


def render_chunks(chunks: list[Chunk]) -> list[str]:
    """Every chunk, grouped by file, in document order, with what decided its section."""
    out: list[str] = []
    by_file: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_file[c.metadata.source_file].append(c)
    for source, mine in by_file.items():
        out += ["", "=" * WIDTH, f"{source}  ({len(mine)} chunk(s))", "=" * WIDTH]
        for c in mine:
            m = c.metadata
            where = [f"#{m.chunk_index}", m.section.value, m.element_type.value]
            if m.page_number is not None:
                where.append(f"page {m.page_number}")
            if m.clause_id:
                where.append(f"clause {m.clause_id}")
            method = m.classification_method.value
            out += ["", " | ".join(where),
                    f"  Section: {METHOD_TEXT.get(method, method)} "
                    f"({method}, confidence {m.classification_confidence:.2f})",
                    f"  Headings: {' > '.join(m.heading_path) or '(none)'}",
                    f"  Words: {len(c.text.split())}", "  Text:"]
            out += _wrap(c.text, "    ")
    return out


def write_csv(chunks: list[Chunk], path: Path) -> None:
    """One row per chunk, with an empty column for the section it should have had."""
    with path.open("w", newline="", encoding="utf-8-sig") as f:      # -sig: Excel reads UTF-8
        w = csv.writer(f)
        w.writerow(["source_file", "chunk_index", "page", "clause_id", "element_type",
                    "section", "decided_by", "confidence", "headings", "words", "text",
                    "correct_section", "comment"])
        for c in chunks:
            m = c.metadata
            w.writerow([m.source_file, m.chunk_index, m.page_number or "", m.clause_id or "",
                        m.element_type.value, m.section.value, m.classification_method.value,
                        f"{m.classification_confidence:.2f}", " > ".join(m.heading_path),
                        len(c.text.split()), c.text, "", ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.ingestion.inspect_chunks",
                                     description="Show the stored knowledge-base chunks of "
                                                 "one section, to check the classification.")
    parser.add_argument("--section", default="general",
                        choices=[s.value for s in Section] + ["all"],
                        help="section to list (default: general)")
    parser.add_argument("--file", help="only files whose path contains this text")
    parser.add_argument("--csv", action="store_true", help="also write a CSV for marking up")
    parser.add_argument("--out-dir", default="reports", help="output folder (default: reports)")
    parser.add_argument("--print", action="store_true", help="also show the chunks on screen")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)

    from contract_review.pipeline.vector_store import StoreError, VectorStoreConfig, read_chunks

    config = VectorStoreConfig.from_env(args.env_file)
    try:
        everything = read_chunks(config)
    except StoreError as exc:
        print(f"Cannot read the chunks: {exc}", file=sys.stderr)
        return 1
    if args.file:
        needle = args.file.lower().replace("\\", "/")
        everything = [c for c in everything
                      if needle in c.metadata.source_file.lower().replace("\\", "/")]
    chosen = everything if args.section == "all" else \
        [c for c in everything if c.metadata.section.value == args.section]

    now = datetime.now()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"chunks_{args.section}_{now:%Y%m%d-%H%M%S}"
    overview = render_overview(everything)
    lines = ["=" * WIDTH, f"KNOWLEDGE-BASE CHUNKS - SECTION: {args.section.upper()}", "=" * WIDTH,
             f"Vector store: {config.url or config.path} (collection {config.collection})",
             f"Created:      {now:%Y-%m-%d %H:%M}"]
    if args.file:
        lines.append(f"Files:        only paths containing '{args.file}'")
    lines += ["", "ALL SECTIONS"] + overview + ["", "HOW A CHUNK GETS ITS SECTION", "-" * WIDTH]
    lines += [line for text in (
        "1. document_mapping: the manifest of the file's folder gives the section.",
        "2. heading_rule: a heading above the text contains a section keyword.",
        "3. clause_number_rule: the clause number belongs to a known template section.",
        "4. default_general: none of the above, so the chunk is 'general'. General chunks are "
        "compared with every section during a review.") for line in _wrap(text, "  ")]
    lines += ["", f"{len(chosen)} chunk(s) in section '{args.section}' from "
                  f"{len({c.metadata.source_file for c in chosen})} file(s)."]
    lines += render_chunks(chosen) if chosen else ["", "None."]
    text_path = out_dir / f"{stem}.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(overview))
    print(f"\n{len(chosen)} chunk(s) in section '{args.section}'.")
    if args.print:
        print("\n".join(render_chunks(chosen)))
    print(f"Chunks: {text_path.resolve()}")
    if args.csv:
        csv_path = out_dir / f"{stem}.csv"
        write_csv(chosen, csv_path)
        print(f"Sheet:  {csv_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
