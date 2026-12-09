"""chunk.py - piece 2 of the pipeline: ParsedDocument -> list[Chunk].

    parse ──► chunk ──► embed ──► vector_store (ingestion)
                                  └──► retrieve   (draft review)

A chunk is the unit that is embedded, stored and retrieved. Rules:

  paragraph / list   one chunk; longer than max_words -> split at sentence ends with overlap;
                     tiny fragments (signature lines ...) merged into the chunk before them
  table              ONE CHUNK PER ROW ("Caption | Header: value; Header: value"), so a single
                     row is found and still makes sense; plus one whole-table chunk for display
                     when the table is small enough to embed
  image              one chunk: caption + diagram labels + text read from the picture

Every chunk gets exactly one section:
  1. knowledge-base folder (SourceInfo.section_hint)   -> DOCUMENT_MAPPING   (folder decides)
  2. words in the heading path ("Service Terms")        -> HEADING_RULE
  3. template clause number ("4.2" -> service)          -> CLAUSE_NUMBER_RULE
  4. nothing matched                                    -> general, DEFAULT_GENERAL
All deterministic. LLM_FALLBACK is reserved for later, for documents no rule can place.
"""
from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from contract_review.common.models import (
    Chunk,
    ClassificationMethod,
    ElementType,
    ParsedDocument,
    ParsedElement,
    Section,
)

__all__ = ["ChunkConfig", "chunk", "classify_section", "new_run_id"]

# Names in .env (or real environment variables, which win over .env).
ENV_NAMES = {
    "max_words": "CHUNK_MAX_WORDS",
    "overlap_words": "CHUNK_OVERLAP_WORDS",
    "min_words": "CHUNK_MIN_WORDS",
    "keep_whole_tables": "CHUNK_KEEP_WHOLE_TABLES",
}


# ---------- Config ----------

DEFAULT_HEADING_KEYWORDS: dict[Section, tuple[str, ...]] = {
    Section.LEGAL: ("legal", "liability", "indemn", "confidential", "intellectual property",
                    "dispute", "governing law", "warrant", "termination"),
    Section.MANUFACTURING: ("manufactur", "production", "quality", "inspection",
                            "bill of materials", "tooling", "specification", "delivery"),
    Section.SERVICE: ("service", "maintenance", "commissioning", "field support",
                      "spare part", "service level"),
    Section.SUSTAINABILITY: ("sustainab", "environment", "emission", "circular",
                             "human rights", "responsible sourcing", "esg"),
}

# The standard template: top-level clause number -> section.
DEFAULT_CLAUSE_SECTIONS: dict[str, Section] = {
    "1": Section.GENERAL, "2": Section.LEGAL, "3": Section.MANUFACTURING,
    "4": Section.SERVICE, "5": Section.SUSTAINABILITY, "6": Section.GENERAL,
}


MAX_WORDS_LIMIT = 380    # ~512 tokens for bge-small-en-v1.5 at ~1.3 tokens per word


@dataclass(frozen=True)
class ChunkConfig:
    # bge-small-en-v1.5 reads at most 512 tokens; ~1.3 tokens per word -> 300 words is safe.
    max_words: int = 300
    overlap_words: int = 40          # repeated at the start of the next piece of a long text
    min_words: int = 6               # shorter text fragments are merged into the chunk before
    keep_whole_tables: bool = True   # also store the full table (display, whole-table matches)
    heading_keywords: dict[Section, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_HEADING_KEYWORDS))
    clause_sections: dict[str, Section] = field(
        default_factory=lambda: dict(DEFAULT_CLAUSE_SECTIONS))

    def __post_init__(self) -> None:
        if not 1 <= self.max_words <= MAX_WORDS_LIMIT:
            raise ValueError(f"max_words must be 1-{MAX_WORDS_LIMIT}: bge-small reads at most "
                             f"512 tokens (~{MAX_WORDS_LIMIT} words), got {self.max_words}")
        if not 0 <= self.overlap_words < self.max_words:
            raise ValueError(f"overlap_words must be 0 or more and below max_words "
                             f"({self.max_words}), got {self.overlap_words}")
        if not 0 <= self.min_words < self.max_words:
            raise ValueError(f"min_words must be 0 or more and below max_words "
                             f"({self.max_words}), got {self.min_words}")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> ChunkConfig:
        """Sizes from .env (CHUNK_MAX_WORDS, ...); a name that is not set keeps its default.
        Real environment variables win over the file. Impossible values are refused."""
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)          # does nothing if the file is missing
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = os.environ.get(var)
            if raw is None or not raw.strip():
                continue
            values[name] = _env_bool(var, raw) if name == "keep_whole_tables" \
                else _env_int(var, raw)
        return cls(**values)


def _env_int(var: str, raw: str) -> int:
    try:
        return int(raw.strip())
    except ValueError:
        raise ValueError(f"{var} must be a whole number, got {raw!r}") from None


def _env_bool(var: str, raw: str) -> bool:
    value = raw.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError(f"{var} must be true or false, got {raw!r}")


def new_run_id() -> str:
    """One ID per ingestion run or draft review, stored on every chunk (provenance)."""
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


# ---------- Public API ----------

def chunk(doc: ParsedDocument, *, run_id: str,
          config: ChunkConfig | None = None) -> list[Chunk]:
    """Cut a parsed document into chunks with full metadata, in document order."""
    cfg = config or ChunkConfig()
    pieces: list[tuple[str, ElementType, ParsedElement, dict]] = []
    for position, el in enumerate(_merge_fragments(doc.elements, cfg)):
        pieces.extend(_pieces(el, cfg, table_key=f"{doc.doc_id}:{position}"))

    chunks = []
    for index, (text, element_type, el, table) in enumerate(pieces):
        section, method, confidence = classify_section(el, doc, cfg)
        chunks.append(Chunk.create(
            text,
            doc_id=doc.doc_id,
            chunk_index=index,
            source_file=doc.source_file,
            doc_type=doc.source.doc_type,
            contract_id=doc.source.contract_id,
            version=doc.source.version,
            section=section,
            classification_method=method,
            classification_confidence=confidence,
            clause_id=el.clause_id,
            parent_clause_id=_parent(el.clause_id),
            heading_path=el.heading_path,
            element_type=element_type,
            page_number=el.page_number,
            run_id=run_id,
            **table,
        ))
    return chunks


# ---------- Section classification ----------

def classify_section(el: ParsedElement, doc: ParsedDocument,
                     cfg: ChunkConfig) -> tuple[Section, ClassificationMethod, float]:
    if doc.source.section_hint is not None:                       # 1. folder decides
        return doc.source.section_hint, ClassificationMethod.DOCUMENT_MAPPING, 1.0
    for heading in el.heading_path:                                 # 2. heading words,
        lower = heading.lower()                                     #    top level first
        for section, words in cfg.heading_keywords.items():
            if any(w in lower for w in words):
                return section, ClassificationMethod.HEADING_RULE, 1.0
    if el.clause_id:                                                # 3. template number
        section = cfg.clause_sections.get(el.clause_id.split(".")[0])
        if section is not None:
            return section, ClassificationMethod.CLAUSE_NUMBER_RULE, 0.9
    return Section.GENERAL, ClassificationMethod.DEFAULT_GENERAL, 0.0   # 4. unknown


# ---------- Elements -> pieces of text ----------

def _pieces(el: ParsedElement, cfg: ChunkConfig, *,
            table_key: str = "") -> list[tuple[str, ElementType, ParsedElement, dict]]:
    """Text pieces of one element, each with its table layout (empty for text and images).
    A table row keeps its cells and the header, so it can be written back as a table row."""
    if el.element_type == ElementType.TABLE and el.table is not None:
        table = el.table
        prefix = f"{table.caption} | " if table.caption else ""
        header = None if table.key_value else list(table.header)
        out = [(prefix + table.row_text(i), ElementType.TABLE_ROW, el,
                {"table_key": table_key, "table_header": header,
                 "table_cells": list(table.rows[i])})
               for i in range(len(table.rows)) if table.row_text(i)]
        whole = (f"{table.caption}\n" if table.caption else "") + table.to_markdown()
        if cfg.keep_whole_tables and _words(whole) <= cfg.max_words:
            out.append((whole, ElementType.TABLE, el,
                        {"table_key": table_key, "table_header": header}))
        return out
    if el.element_type in (ElementType.TEXT, ElementType.LIST):
        return [(part, el.element_type, el, {}) for part in _split(el.text, cfg)]
    return [(el.text, el.element_type, el, {})]                   # image


def _merge_fragments(elements: list[ParsedElement], cfg: ChunkConfig) -> list[ParsedElement]:
    """Text shorter than min_words ("Name / Title / Date", a lone label) means little alone:
    append it to the previous text chunk of the same clause. Tables/images are never merged."""
    out: list[ParsedElement] = []
    for el in elements:
        prev = out[-1] if out else None
        if (el.element_type == ElementType.TEXT and _words(el.text) < cfg.min_words
                and prev is not None and prev.element_type == ElementType.TEXT
                and prev.heading_path == el.heading_path):
            out[-1] = prev.model_copy(update={"text": f"{prev.text}\n{el.text}"})
        else:
            out.append(el)
    return out


_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\"'•\d])")


def _split(text: str, cfg: ChunkConfig) -> list[str]:
    """Split long text at sentence ends into pieces of at most max_words. The last sentences
    of a piece (up to overlap_words) start the next one, so no clause is cut off from the
    sentence that gives it meaning."""
    if _words(text) <= cfg.max_words:
        return [text]
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    sentences = [part for s in sentences for part in _hard_split(s, cfg.max_words)]
    pieces: list[list[str]] = [[]]
    for s in sentences:
        if pieces[-1] and _words(" ".join(pieces[-1] + [s])) > cfg.max_words:
            overlap: list[str] = []
            for prev in reversed(pieces[-1]):
                if _words(" ".join([prev] + overlap + [s])) > cfg.max_words or \
                        _words(" ".join([prev] + overlap)) > cfg.overlap_words:
                    break
                overlap.insert(0, prev)
            pieces.append(overlap)
        pieces[-1].append(s)
    return [" ".join(p) for p in pieces if p]


def _hard_split(sentence: str, max_words: int) -> list[str]:
    """A single 'sentence' longer than max_words (a run-on clause, a list without full stops)."""
    words = sentence.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _words(text: str) -> int:
    return len(text.split())


def _parent(clause_id: str | None) -> str | None:
    if not clause_id or "." not in clause_id:
        return None
    return clause_id.rsplit(".", 1)[0]
