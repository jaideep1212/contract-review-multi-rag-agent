"""retrieve.py - piece 5 of the pipeline: for every clause of a draft, the most similar
clauses in the knowledge base.

    draft file ─► parse ─► chunk ─► embed (memory only) ─► vector_store.search, per clause
                                                             ▼
                                         DraftReview: clause by clause, best matches first

Rules:
  - The draft's sections are decided by meaning (classify.py): the knowledge-base passages
    most similar to a clause vote for their team. Below CLASSIFY_GENERAL_BELOW confidence the
    clause is "general". Headings, keywords and clause numbers of the draft decide nothing.
  - Same section: a service clause is compared with service clauses only. A general clause
    is compared with everything.
  - Table rows are searched one by one; the whole-table chunk is for display and is not used
    as a query (each row's matches would otherwise appear twice).
  - Drafts stay in memory: nothing about them is written. Reviews are cached in memory by the
    draft's content id - the same file again is instant, a changed file is reviewed fresh.
  - ask() answers a typed question with the search instruction of the embedding model.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from contract_review.common.models import (
    Chunk,
    DocType,
    ElementType,
    ParsedDocument,
    Section,
    SourceInfo,
)

from .chunk import ChunkConfig, chunk, new_run_id
from .classify import ClassifyConfig, ClauseSection, SectionClassifier
from .embed import EmbeddedChunk, Embedder
from .vector_store import SearchHit, VectorStore

__all__ = ["ClauseMatches", "DraftReview", "RetrieveConfig", "Retriever"]

ENV_NAMES = {"top_k": "RETRIEVE_TOP_K", "min_score": "RETRIEVE_MIN_SCORE",
             "same_section": "RETRIEVE_SAME_SECTION", "cache_size": "RETRIEVE_CACHE_SIZE"}
KNOWLEDGE_BASE_TYPES = tuple(t for t in DocType if t != DocType.CONTRACT_DRAFT)
QUERY_TYPES = (ElementType.TEXT, ElementType.LIST, ElementType.TABLE_ROW, ElementType.IMAGE)


# ---------- Config ----------

@dataclass(frozen=True)
class RetrieveConfig:
    top_k: int = 5                       # matches per draft clause
    min_score: float | None = None       # drop matches below this cosine similarity (0-1)
    same_section: bool = True            # compare within the clause's own section
    cache_size: int = 16                 # draft reviews kept in memory
    doc_types: tuple[DocType, ...] = KNOWLEDGE_BASE_TYPES   # what counts as evidence

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"top_k must be 1 or more, got {self.top_k}")
        if self.min_score is not None and not -1.0 <= self.min_score <= 1.0:
            raise ValueError(f"min_score must be between -1 and 1, got {self.min_score}")
        if self.cache_size < 0:
            raise ValueError(f"cache_size must be 0 or more, got {self.cache_size}")
        if DocType.CONTRACT_DRAFT in self.doc_types:
            raise ValueError("drafts are not evidence: contract_draft cannot be in doc_types")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> RetrieveConfig:
        """Settings from .env (RETRIEVE_TOP_K, ...); a name that is not set keeps its default.
        Real environment variables win over the file."""
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = (os.environ.get(var) or "").strip()
            if not raw:
                continue
            try:
                if name in ("top_k", "cache_size"):
                    values[name] = int(raw)
                elif name == "min_score":
                    values[name] = float(raw)
                elif raw.lower() in ("true", "1", "yes", "false", "0", "no"):
                    values[name] = raw.lower() in ("true", "1", "yes")
                else:
                    raise ValueError
            except ValueError:
                kind = {"top_k": "a whole number", "cache_size": "a whole number",
                        "min_score": "a number", "same_section": "true or false"}[name]
                raise ValueError(f"{var} must be {kind}, got {raw!r}") from None
        return cls(**values)


# ---------- Results ----------

@dataclass(frozen=True)
class ClauseMatches:
    """One draft chunk and its best knowledge-base matches, best first."""
    draft: Chunk
    hits: list[SearchHit]

    @property
    def best_score(self) -> float | None:
        return self.hits[0].score if self.hits else None


@dataclass(frozen=True)
class DraftReview:
    doc_id: str                          # the draft's content id (also the cache key)
    source_file: str
    run_id: str
    matches: list[ClauseMatches]         # document order
    warnings: list[str] = field(default_factory=list)   # from parsing the draft
    sections: list[ClauseSection] = field(default_factory=list)   # one per clause, in order

    def by_clause(self) -> dict[str | None, list[ClauseMatches]]:
        """Matches grouped by clause number ("4.2" -> its chunks), in document order."""
        out: dict[str | None, list[ClauseMatches]] = {}
        for m in self.matches:
            out.setdefault(m.draft.metadata.clause_id, []).append(m)
        return out

    def by_section(self) -> dict[Section, list[ClauseMatches]]:
        """Matches grouped by section - one list per review team."""
        out: dict[Section, list[ClauseMatches]] = {}
        for m in self.matches:
            out.setdefault(m.draft.metadata.section, []).append(m)
        return out


# ---------- Retriever ----------

class Retriever:
    """Reviews drafts against the knowledge base. Create one and reuse it: the embedding model
    and the draft cache live as long as the Retriever."""

    def __init__(self, store: VectorStore, embedder: Embedder, *,
                 config: RetrieveConfig | None = None,
                 chunk_config: ChunkConfig | None = None, parse_config=None,
                 classify_config: ClassifyConfig | None = None) -> None:
        if store.model_name != embedder.model_name:
            raise ValueError(f"store was built with {store.model_name}, embedder uses "
                             f"{embedder.model_name}")
        self.store = store
        self.embedder = embedder
        self.config = config or RetrieveConfig()
        self.chunk_config = chunk_config or ChunkConfig()
        self.parse_config = parse_config
        self.classifier = SectionClassifier(store, classify_config, self.config.doc_types)
        self._cache: OrderedDict[str, DraftReview] = OrderedDict()

    # --- drafts
    def review_draft(self, path: str | Path, *, contract_id: str | None = None,
                     exclude_contract_id: str | None = None) -> DraftReview:
        """Parse a draft file and find matches for every clause (all in memory).

        contract_id: the draft's contract, kept on its chunks.
        exclude_contract_id: leave one contract out of the evidence, if needed.
        """
        from .parse import parse
        source = SourceInfo(doc_type=DocType.CONTRACT_DRAFT, contract_id=contract_id)
        doc = parse(path, source, config=self.parse_config)     # no root: nothing saved
        return self.review_document(doc, exclude_contract_id=exclude_contract_id)

    def review_document(self, doc: ParsedDocument, *,
                        exclude_contract_id: str | None = None) -> DraftReview:
        """Same as review_draft, for an already parsed draft."""
        if doc.source.doc_type != DocType.CONTRACT_DRAFT:
            raise ValueError(f"{doc.source_file} is a {doc.source.doc_type.value}, not a "
                             "draft: knowledge-base documents are ingested, not reviewed")
        key = f"{doc.doc_id}|{exclude_contract_id}"
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        run_id = new_run_id()
        queries = [c for c in chunk(doc, run_id=run_id, config=self.chunk_config)
                   if c.metadata.element_type in QUERY_TYPES]
        embedded = self.embedder.embed_chunks(queries)           # persist=False: memory only
        embedded, sections = self.classifier.classify(embedded)
        matches = self._search(embedded, exclude_contract_id)
        review = DraftReview(doc_id=doc.doc_id, source_file=doc.source_file, run_id=run_id,
                             matches=matches, warnings=list(doc.warnings), sections=sections)
        if self.config.cache_size:
            self._cache[key] = review
            while len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)                  # forget the oldest
        return review

    def search_chunks(self, chunks: Iterable[Chunk], *,
                      exclude_contract_id: str | None = None) -> list[ClauseMatches]:
        """Matches for chunks that are already cut, using the section they carry (embedded in
        memory only)."""
        embedded = self.embedder.embed_chunks(list(chunks))     # persist=False: memory only
        return self._search(embedded, exclude_contract_id)

    def _search(self, embedded: list[EmbeddedChunk],
                exclude_contract_id: str | None) -> list[ClauseMatches]:
        out = []
        for e in embedded:
            section = e.chunk.metadata.section
            sections = [section] if self.config.same_section and section != Section.GENERAL \
                else None
            hits = self.store.search(e.vector, k=self.config.top_k, sections=sections,
                                     doc_types=self.config.doc_types,
                                     exclude_contract_id=exclude_contract_id,
                                     min_score=self.config.min_score)
            out.append(ClauseMatches(e.chunk, hits))
        return out

    # --- typed questions
    def ask(self, question: str, *, sections: Iterable[Section] | None = None,
            k: int | None = None) -> list[SearchHit]:
        """A typed question ("P1 response times we accepted before?") against the knowledge
        base, best matches first."""
        if not question.strip():
            raise ValueError("question must not be empty")
        vector = self.embedder.embed_query(question)
        return self.store.search(vector, k=k or self.config.top_k, sections=sections,
                                 doc_types=self.config.doc_types,
                                 min_score=self.config.min_score)

    def clear_cache(self) -> None:
        self._cache.clear()
