"""master_agent.py - the orchestrator of a draft review.

    draft ─► MasterAgent
               1. parse, chunk, embed (memory only)
               2. file every part by the contract template (template.py): heading 2 Legal,
                  3 Manufacturing, 4 Service, 5 Sustainability; headings 1 and 6 are fixed -
                  set aside, copied into the final contract as they are.
                  SECTION_ROUTING=contextual instead files sections 2-5 by meaning: ONE
                  similarity search per part over the whole knowledge base classifies every
                  clause (classify.py) - a team, or General below CLASSIFY_GENERAL_BELOW
                  confidence - and is kept as the agents' candidates. Parts without a known
                  heading number are always filed by meaning
               3. hand each team's clauses, with their candidates, to its section agent -
                  all four in parallel; each adds keyword search (no second vector search)
                  General clauses go to all four agents, and the master itself searches
                  the knowledge base's own General chunks (files with no team folder);
                  the best passages from any section are kept
               4. combine the answers into one DraftReview: 5 parts (4 teams + General)
             ─► ReportAgent (report_agent.py, not with --nollm) writes the final report

The parse, chunk and embed steps are the same functions the ingestion uses
(pipeline/parse.py, chunk.py, embed.py), with the same settings.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from contract_review.common.models import (
    Chunk,
    DocType,
    ParsedDocument,
    Section,
    SourceInfo,
)
from contract_review.pipeline.chunk import ChunkConfig, chunk, new_run_id
from contract_review.pipeline.classify import TEAM_SECTIONS, ClassifyConfig, SectionClassifier
from contract_review.pipeline.embed import EmbeddedChunk, Embedder
from contract_review.pipeline.retrieve import (
    QUERY_TYPES,
    ClauseMatches,
    DraftReview,
    RetrieveConfig,
)
from contract_review.pipeline.template import TemplateConfig
from contract_review.pipeline.template import decisions as template_decisions
from contract_review.pipeline.template import split as template_split
from contract_review.pipeline.vector_store import SearchHit, VectorStore

from .section_agent import AgentRun, SectionAgent

__all__ = ["MasterAgent"]


class MasterAgent:
    """Reviews drafts with four section agents. Create one and reuse it: the embedding model,
    the agents' keyword indexes and the review cache live as long as the MasterAgent."""

    def __init__(self, store: VectorStore, embedder: Embedder, *,
                 config: RetrieveConfig | None = None,
                 chunk_config: ChunkConfig | None = None, parse_config=None,
                 classify_config: ClassifyConfig | None = None,
                 template: TemplateConfig | None = None) -> None:
        if store.model_name != embedder.model_name:
            raise ValueError(f"store was built with {store.model_name}, embedder uses "
                             f"{embedder.model_name}")
        self.store = store
        self.embedder = embedder
        self.config = config or RetrieveConfig()
        self.chunk_config = chunk_config or ChunkConfig()
        self.parse_config = parse_config
        self.template = template or TemplateConfig()
        self.classifier = SectionClassifier(store, classify_config, self.config.doc_types)
        self.agents = {s: SectionAgent(s, store, self.config) for s in TEAM_SECTIONS}
        self._cache: OrderedDict[str, DraftReview] = OrderedDict()

    # --- drafts
    def review_draft(self, path: str | Path, *, contract_id: str | None = None,
                     exclude_contract_id: str | None = None) -> DraftReview:
        """Parse a draft file and review every clause (all in memory)."""
        from contract_review.pipeline.parse import parse
        start = time.perf_counter()
        source = SourceInfo(doc_type=DocType.CONTRACT_DRAFT, contract_id=contract_id)
        doc = parse(path, source, config=self.parse_config)     # no root: nothing saved
        parsed = time.perf_counter() - start
        review = self.review_document(doc, exclude_contract_id=exclude_contract_id)
        review.timings.setdefault("parse", round(parsed, 3))
        return review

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

        timings: dict[str, float] = {}
        t = time.perf_counter()
        run_id = new_run_id()
        queries = [c for c in chunk(doc, run_id=run_id, config=self.chunk_config)
                   if c.metadata.element_type in QUERY_TYPES]
        embedded = self.embedder.embed_chunks(queries)           # persist=False: memory only
        timings["chunk_and_embed"] = round(time.perf_counter() - t, 3)

        t = time.perf_counter()
        fixed, routed, by_meaning = template_split(embedded, self.template)
        sections, candidates = template_decisions(routed), None
        if by_meaning:                                  # contextual: one search per part
            by_meaning, found, candidates = self.classifier.classify(
                by_meaning, exclude_contract_id=exclude_contract_id, with_candidates=True)
            sections += found
        filed = {e.chunk.metadata.chunk_id: e for e in [*routed, *by_meaning]}
        reviewed = [filed[e.chunk.metadata.chunk_id] for e in embedded
                    if e.chunk.metadata.chunk_id in filed]               # document order
        embedded_all, embedded = embedded, reviewed
        timings["search_and_classify"] = round(time.perf_counter() - t, 3)

        t = time.perf_counter()
        matches, runs = self._dispatch(embedded, exclude_contract_id, candidates)
        timings["section_agents"] = round(time.perf_counter() - t, 3)

        review = DraftReview(doc_id=doc.doc_id, source_file=doc.source_file, run_id=run_id,
                             matches=matches, warnings=list(doc.warnings), sections=sections,
                             agent_runs=runs, timings=timings,
                             section_best=_section_best(matches, candidates),
                             vectors={e.chunk.metadata.chunk_id: list(e.vector)
                                      for e in embedded_all},
                             fixed=[e.chunk for e in fixed],
                             routing=self.template.routing)
        if self.config.cache_size:
            self._cache[key] = review
            while len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)                  # forget the oldest
        return review

    def remember_draft(self, review: DraftReview, report: dict, draft_store, *,
                       review_id: str, draft_path: str | Path, report_file: str) -> int:
        """Keep the reviewed draft's parts and vectors in the draft store (a second Qdrant
        folder), so the negotiation agent can compare the final contract with them later.
        The parts carry the ids, clauses and sections of the review report."""
        from datetime import datetime

        from contract_review.pipeline.draft_store import (
            ReviewInfo,
            file_sha256,
            parts_from_report,
        )
        parts = parts_from_report(report, review.vectors, fixed=review.fixed)
        info = ReviewInfo(review_id=review_id, draft_file=Path(draft_path).name,
                          draft_sha256=file_sha256(draft_path), report_file=report_file,
                          created=datetime.now().isoformat(timespec="seconds"),
                          embedding_model=self.embedder.model_name,
                          dimension=self.embedder.dimension, parts=len(parts))
        return draft_store.save_review(info, parts)

    def search_chunks(self, chunks: Iterable[Chunk], *,
                      exclude_contract_id: str | None = None) -> list[ClauseMatches]:
        """Matches for chunks that are already cut, using the section they carry."""
        embedded = self.embedder.embed_chunks(list(chunks))     # persist=False: memory only
        return self._dispatch(embedded, exclude_contract_id)[0]

    def ask(self, question: str, *, sections: Iterable[Section] | None = None,
            k: int | None = None) -> list[SearchHit]:
        """A typed question against the knowledge base, best matches first."""
        if not question.strip():
            raise ValueError("question must not be empty")
        vector = self.embedder.embed_query(question)
        return self.store.search(vector, k=k or self.config.top_k, sections=sections,
                                 doc_types=self.config.doc_types,
                                 min_score=self.config.min_score)

    def clear_cache(self) -> None:
        self._cache.clear()

    # --- the hand-over
    def _dispatch(self, embedded: list[EmbeddedChunk], exclude_contract_id,
                  candidates: dict | None = None) -> tuple[list[ClauseMatches], list[AgentRun]]:
        """Each agent gets its team's clauses plus every General clause; all run at once."""
        work: dict[Section, list[EmbeddedChunk]] = {s: [] for s in TEAM_SECTIONS}
        for e in embedded:
            section = e.chunk.metadata.section
            if self.config.same_section and section in work:
                work[section].append(e)
            else:                                                 # General: every agent
                for items in work.values():
                    items.append(e)
        busy = {s: items for s, items in work.items() if items}
        general = [e for e in embedded
                   if not (self.config.same_section and e.chunk.metadata.section in work)]

        def run(section):
            return section, self.agents[section].search(
                busy[section], exclude_contract_id=exclude_contract_id, candidates=candidates)

        with ThreadPoolExecutor(max_workers=max(1, len(busy))) as pool:
            answers = dict(pool.map(run, busy))

        found: dict[str, list[SearchHit]] = {}
        for _section, (results, _) in answers.items():
            for m in results:
                found.setdefault(m.draft.metadata.chunk_id, []).extend(m.hits)
        if general:                     # knowledge-base chunks that belong to no team
            start = time.perf_counter()
            for e in general:
                cid = e.chunk.metadata.chunk_id
                if candidates is not None:              # from the master's own search
                    own = [h for h in candidates.get(cid, [])
                           if h.chunk.metadata.section == Section.GENERAL
                           and (self.config.min_score is None
                                or h.score >= self.config.min_score)][:self.config.top_k]
                else:
                    own = self.store.search(
                        e.vector, k=self.config.top_k, sections=[Section.GENERAL],
                        doc_types=self.config.doc_types,
                        exclude_contract_id=exclude_contract_id,
                        min_score=self.config.min_score)
                found.setdefault(cid, []).extend(own)
            answers[Section.GENERAL] = ([], AgentRun("master (General)", len(general),
                                                     time.perf_counter() - start))
        matches = []
        for e in embedded:                                        # document order
            hits = found.get(e.chunk.metadata.chunk_id, [])
            best: dict[str, SearchHit] = {}
            for h in hits:                                        # same passage once
                cid = h.chunk.metadata.chunk_id
                if cid not in best or h.score > best[cid].score:
                    best[cid] = h
            ranked = sorted(best.values(), key=lambda h: -h.score)[:self.config.top_k]
            matches.append(ClauseMatches(e.chunk, ranked))
        runs = [answers[s][1] for s in (*TEAM_SECTIONS, Section.GENERAL) if s in answers]
        return matches, runs


def _section_best(matches: list[ClauseMatches], candidates: dict | None) -> dict[str, dict]:
    """For every draft part: the most similar passage of each team section, taken from the
    master's search of the whole knowledge base and the agents' answers (no extra search)."""
    out: dict[str, dict] = {}
    for m in matches:
        cid = m.draft.metadata.chunk_id
        best: dict[Section, SearchHit] = {}
        for h in [*(candidates or {}).get(cid, []), *m.hits]:
            s = h.chunk.metadata.section
            if s in TEAM_SECTIONS and (s not in best or h.score > best[s].score):
                best[s] = h
        out[cid] = best
    return out
