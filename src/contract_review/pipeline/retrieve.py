"""retrieve.py - piece 5 of the pipeline: settings and results of the draft review.

The work itself is done by agents (src/contract_review/agents/):

    MasterAgent      parse ─► chunk ─► embed ─► classify the draft (memory only)
        ├── legal agent           ┐
        ├── manufacturing agent   │  in parallel: hybrid search (meaning + keywords)
        ├── service agent         │  in their own section of the knowledge base
        └── sustainability agent  ┘
    General clauses (confidence below CLASSIFY_GENERAL_BELOW) go to all four agents; the
    master keeps the best passages from any section.
                                ▼
    DraftReview: 5 parts (4 teams + General), clause by clause, best matches first

This module holds what those agents share: RetrieveConfig, ClauseMatches and DraftReview.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from contract_review.common.models import (
    Chunk,
    DocType,
    ElementType,
    Section,
)

from .classify import ClauseSection
from .vector_store import SearchHit

__all__ = ["ClauseMatches", "DraftReview", "QUERY_TYPES", "RetrieveConfig"]

ENV_NAMES = {"top_k": "RETRIEVE_TOP_K", "min_score": "RETRIEVE_MIN_SCORE",
             "same_section": "RETRIEVE_SAME_SECTION", "cache_size": "RETRIEVE_CACHE_SIZE",
             "hybrid": "RETRIEVE_HYBRID", "prefetch": "RETRIEVE_PREFETCH"}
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
    hybrid: bool = True                  # section agents add keyword (BM25) search
    prefetch: int = 20                   # candidates per search before fusing the two lists
    rrf_k: int = 60                      # reciprocal rank fusion constant (the usual value)

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"top_k must be 1 or more, got {self.top_k}")
        if self.min_score is not None and not -1.0 <= self.min_score <= 1.0:
            raise ValueError(f"min_score must be between -1 and 1, got {self.min_score}")
        if self.prefetch < 1:
            raise ValueError(f"prefetch must be 1 or more, got {self.prefetch}")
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
                if name in ("top_k", "cache_size", "prefetch"):
                    values[name] = int(raw)
                elif name == "min_score":
                    values[name] = float(raw)
                elif raw.lower() in ("true", "1", "yes", "false", "0", "no"):
                    values[name] = raw.lower() in ("true", "1", "yes")
                else:
                    raise ValueError
            except ValueError:
                kind = {"top_k": "a whole number", "cache_size": "a whole number",
                        "prefetch": "a whole number", "min_score": "a number",
                        "same_section": "true or false", "hybrid": "true or false"}[name]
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
    agent_runs: list = field(default_factory=list)       # AgentRun per agent: who did what
    timings: dict[str, float] = field(default_factory=dict)        # seconds per stage
    # chunk id -> {team section: its most similar passage}: how close each draft part comes
    # to every team, not only to the one it was filed under (the Excel "no close match" sheet)
    section_best: dict[str, dict] = field(default_factory=dict)
    # chunk id -> the draft part's vector (memory only; the master agent stores them in the
    # draft store for the negotiation agent)
    vectors: dict[str, list[float]] = field(default_factory=dict)
    # the template's fixed sections (1 and 6): copied into the final contract as they are -
    # not searched, not in the report; kept in the draft store with the other parts
    fixed: list = field(default_factory=list)
    routing: str = "contextual"               # how sections were filed: template / contextual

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
