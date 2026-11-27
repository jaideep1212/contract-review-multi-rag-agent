"""parse.py - piece 1 of the pipeline: any file -> ParsedDocument.

    parse ──► chunk ──► embed ──► vector_store (ingestion)
                                  └──► retrieve   (draft review)

Used the same way by both flows; only the ID and image handling differ:

    knowledge base:  parse(path, source, root=kb_root)  -> doc_id from the path under kb_root,
                                                           picture/table crops saved (asset_dir)
    draft:           parse(path, source)                 -> doc_id from the file bytes (same file
                                                           = same id = cache key); nothing saved

Inside:  backend.partition_file  (unstructured reads the file)
         postprocess.to_blocks   (contract-aware fixes: headings, tables, figures, noise)
         _assemble               (heading context for every element)
"""
from __future__ import annotations

from pathlib import Path

from contract_review.common.models import (
    ElementType,
    ParsedDocument,
    ParsedElement,
    SourceInfo,
    make_content_id,
    make_doc_id,
)

from .parsers.backend import PartitionError, partition_file
from .parsers.base import TOC_TITLE, Block, ParseConfig, ParseContext
from .parsers.postprocess import to_blocks

__all__ = ["ParseConfig", "ParseError", "parse"]

PARSER_NAME = "unstructured"


class ParseError(RuntimeError):
    """The file could not be parsed. The message names the file and the reason."""


def parse(path: str | Path, source: SourceInfo, *, root: str | Path | None = None,
          config: ParseConfig | None = None) -> ParsedDocument:
    """Parse one file into clean elements with heading context.

    root given -> knowledge-base file: stable doc_id from its path relative to root, and
                  picture/table crops are saved under config.asset_dir/<doc_id> (if set).
    root None  -> draft: doc_id from the file bytes; nothing is ever written to disk,
                  even if config.asset_dir is set.
    """
    path = Path(path)
    cfg = config or ParseConfig()
    if not path.is_file():
        raise ParseError(f"file not found: {path}")

    if root is not None:
        source_file = path.resolve().relative_to(Path(root).resolve()).as_posix()
        doc_id = make_doc_id(source_file)
        image_dir = Path(cfg.asset_dir) / doc_id if cfg.asset_dir else None
    else:
        source_file = path.name
        doc_id = make_content_id(path.read_bytes())
        image_dir = None                                    # drafts stay in memory

    ctx = ParseContext(config=cfg, doc_id=doc_id, path=path)
    try:
        raw = partition_file(path, cfg.partition, image_dir=image_dir)
    except PartitionError as exc:
        raise ParseError(str(exc)) from exc

    elements = _assemble(to_blocks(raw, ctx), cfg, ctx)
    if not elements:
        ctx.warn("no content extracted")
    pages = [e.page for e in raw if e.page]
    return ParsedDocument(
        doc_id=doc_id,
        source_file=source_file,
        source=source,
        parser=PARSER_NAME,
        page_count=max(pages) if pages else None,
        elements=elements,
        warnings=ctx.warnings,
    )


# ---------- Blocks -> elements with heading context ----------

def _assemble(blocks: list[Block], cfg: ParseConfig, ctx: ParseContext) -> list[ParsedElement]:
    """Walk the blocks once, keeping a stack of the headings above the current position.
    Every non-heading block becomes an element carrying that stack (heading_path) and the
    number of the nearest numbered heading (clause_id)."""
    has_numbered = any(b.kind == "heading" and b.number and b.level == 1 for b in blocks)
    if not has_numbered:
        ctx.warn("no numbered headings found; clause_id will be empty")

    started = not (cfg.skip_front_matter and has_numbered)  # cover/contents come before "1."
    in_toc = False
    stack: list[Block] = []
    elements: list[ParsedElement] = []

    for b in blocks:
        if b.kind == "heading":
            if b.number and b.level == 1:
                started = True
            in_toc = bool(TOC_TITLE.match(b.text.strip()))
            if not started or in_toc:
                continue
            while stack and stack[-1].level >= b.level:
                stack.pop()
            stack.append(b)
            continue
        if not started or in_toc or not b.text.strip():
            continue
        numbered = [h for h in stack if h.number]
        elements.append(ParsedElement(
            text=b.text.strip(),
            element_type=ElementType(b.kind),
            page_number=b.page,
            heading_path=[f"{h.number} {h.text}" if h.number else h.text for h in stack],
            clause_id=numbered[-1].number if numbered else None,
            order=len(elements),
            table=b.table,
            image=b.image,
        ))
    return elements
