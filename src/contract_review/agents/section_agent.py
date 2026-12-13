"""section_agent.py - one specialist per team: Legal, Manufacturing, Service, Sustainability.

The master agent hands each section agent the draft clauses of its team. The agent searches
ONLY its own section of the knowledge base, with hybrid search:

  meaning   this section's share of the master agent's similarity search (bge-small
            vectors) - the master searched once for everyone, so no second vector search
  keywords  BM25 over the section's own chunks - exact terms such as "P1", "ISO 14001",
            "liquidated damages" that a vector can blur
  combined  reciprocal rank fusion (RRF): a passage ranked high by either search rises.
            The score shown in the report stays the cosine similarity, so the bands
            ("very close match" ...) keep their meaning.

Each agent builds its keyword index once, from its own section, when it starts. Agents run in
parallel threads; the local vector store is shared (one process may open it) and serialises
its calls, so the agents never step on each other.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

from contract_review.common.models import Chunk, Section
from contract_review.pipeline.embed import EmbeddedChunk
from contract_review.pipeline.retrieve import ClauseMatches, RetrieveConfig
from contract_review.pipeline.vector_store import SearchHit, VectorStore

__all__ = ["AgentRun", "BM25", "SectionAgent"]

_WORD = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_STOP = frozenset("""a an and are as at be by for from has have in is it its of on or shall
that the this to was were will with within which any all such each""".split())


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class BM25:
    """Okapi BM25 over a fixed set of chunks (k1=1.5, b=0.75)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(" ".join(c.metadata.heading_path) + " " + c.text))
                     for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def top(self, query: str, k: int, keep=None) -> list[tuple[int, float]]:
        """(index into chunks, score) of the k best chunks with a score above 0."""
        terms = [t for t in set(tokens(query)) if t in self.idf]
        if not terms or not self.docs:
            return []
        scored = []
        for i, (d, length) in enumerate(zip(self.docs, self.lengths, strict=True)):
            if keep is not None and not keep(self.chunks[i]):
                continue
            s = 0.0
            for t in terms:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1)))
            if s > 0:
                scored.append((i, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


@dataclass(frozen=True)
class AgentRun:
    """What one agent did - shown in the report so the work split is visible."""
    agent: str
    clauses: int
    seconds: float


class SectionAgent:
    """Retrieval specialist for one team's section of the knowledge base."""

    def __init__(self, section: Section, store: VectorStore,
                 config: RetrieveConfig | None = None) -> None:
        if section == Section.GENERAL:
            raise ValueError("there is no General agent: the master sends General clauses "
                             "to every section agent")
        self.section = section
        self.store = store
        self.config = config or RetrieveConfig()
        self.index = BM25(store.chunks(section)) if self.config.hybrid else None

    @property
    def name(self) -> str:
        return f"{self.section.value} agent"

    def search(self, embedded: list[EmbeddedChunk], *, exclude_contract_id: str | None = None,
               candidates: dict | None = None) -> tuple[list[ClauseMatches], AgentRun]:
        """Best passages of this section for every clause handed over.

        candidates: {chunk id: hits} from the master agent's search of the whole knowledge
        base. The agent takes its own section's share of them instead of searching the
        vector store again. Without candidates it searches the store itself.
        """
        start = time.perf_counter()
        out = [ClauseMatches(e.chunk, self._hits(e, exclude_contract_id, candidates))
               for e in embedded]
        return out, AgentRun(self.name, len(embedded), time.perf_counter() - start)

    # --- internals
    def _allowed(self, exclude_contract_id):
        types = set(self.config.doc_types)

        def keep(c: Chunk) -> bool:
            m = c.metadata
            return m.doc_type in types and not (
                exclude_contract_id is not None and m.contract_id == exclude_contract_id)
        return keep

    def _hits(self, e: EmbeddedChunk, exclude_contract_id, candidates) -> list[SearchHit]:
        cfg = self.config
        pool = max(cfg.prefetch, cfg.top_k)
        if candidates is not None and e.chunk.metadata.chunk_id in candidates:
            # the master already searched the whole knowledge base for this part
            dense = [h for h in candidates.get(e.chunk.metadata.chunk_id, [])
                     if h.chunk.metadata.section == self.section][:pool]
        else:
            dense = self.store.search(e.vector, k=pool, sections=[self.section],
                                      doc_types=cfg.doc_types,
                                      exclude_contract_id=exclude_contract_id)
        if self.index is None:
            return [h for h in dense[:cfg.top_k]
                    if cfg.min_score is None or h.score >= cfg.min_score]

        lexical = self.index.top(e.embedding_text, pool, keep=self._allowed(exclude_contract_id))
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        cosine: dict[str, float] = {}
        for rank, h in enumerate(dense, start=1):
            cid = h.chunk.metadata.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1 / (cfg.rrf_k + rank)
            by_id[cid], cosine[cid] = h.chunk, h.score
        for rank, (i, _) in enumerate(lexical, start=1):
            c = self.index.chunks[i]
            cid = c.metadata.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1 / (cfg.rrf_k + rank)
            by_id.setdefault(cid, c)

        missing = [cid for cid in fused if cid not in cosine]       # found by keywords only
        for cid, vector in self.store.vectors(missing).items():
            cosine[cid] = sum(a * b for a, b in zip(e.vector, vector, strict=True))
        best = sorted(fused, key=lambda cid: -fused[cid])
        hits = [SearchHit(by_id[cid], cosine[cid]) for cid in best if cid in cosine]
        if cfg.min_score is not None:
            hits = [h for h in hits if h.score >= cfg.min_score]
        # RRF chooses WHICH passages; they are shown most similar first, so the clause's
        # verdict still rests on its best cosine similarity.
        return sorted(hits[:cfg.top_k], key=lambda h: -h.score)
