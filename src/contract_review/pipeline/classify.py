"""classify.py - decide which team's section each clause of a draft belongs to, by meaning.

A draft can use any headings and any numbering, so neither keywords nor clause numbers can
decide its sections. The knowledge base, however, is labelled reliably: every knowledge-base
chunk got its section from its folder's manifest. Those chunks are the examples.

For each part of the draft (paragraph, list, table row, image text) ONE search of the whole
knowledge base is made. The master agent reuses that same result as the section agents'
candidates, so no part is searched twice.
  1. Of the passages found, the NEIGHBOURS most similar team passages vote for their section
     (identical passages count once). Closer passages count much more: a passage's weight is
     exp((its similarity - the best similarity) / TEMPERATURE), so the best passage weighs 1
     and one 0.05 less similar weighs about 0.37 (TEMPERATURE 0.05).
  2. One more voter, "nothing close enough", weighs exp((MIN_SIMILARITY - best similarity)
     / TEMPERATURE): almost nothing when the best passage is clearly similar, a lot when even
     the best passage is weak. Without it, a clause unlike anything in the knowledge base
     would still get a high share for whichever team happens to be least unlike it.
     Confidence of a section = its share of all votes (0-1).
  3. A clause (one heading of the draft = one clause, with all its parts) combines its parts'
     votes, each part weighted by how much it found; the clause is as close to the knowledge
     base as its closest part. The section with the highest share wins. Below GENERAL_BELOW (0.60)
     the clause is "general" - and a general clause is compared with every section, so an
     uncertain clause is never left out of the review.
  4. A part that clearly belongs elsewhere (its own best share >= GENERAL_BELOW, in another
     section) is noted, e.g. a sustainability annex listed in a schedules table.

Settings (.env): CLASSIFY_GENERAL_BELOW=0.60, CLASSIFY_NEIGHBOURS=20,
CLASSIFY_TEMPERATURE=0.05, CLASSIFY_MIN_SIMILARITY=0.70.
Run `python -m contract_review.pipeline.classify` to measure how often the classifier is right
on the knowledge base itself (each chunk with its own document left out).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from contract_review.common.models import Chunk, ClassificationMethod, DocType, Section

__all__ = ["ClassifyConfig", "ClauseSection", "SectionClassifier", "TEAM_SECTIONS",
           "clause_key", "clause_title", "evaluate", "main", "render_sections"]

TEAM_SECTIONS = (Section.LEGAL, Section.MANUFACTURING, Section.SERVICE, Section.SUSTAINABILITY)
ENV_NAMES = {"general_below": "CLASSIFY_GENERAL_BELOW", "neighbours": "CLASSIFY_NEIGHBOURS",
             "temperature": "CLASSIFY_TEMPERATURE", "min_similarity": "CLASSIFY_MIN_SIMILARITY"}


@dataclass(frozen=True)
class ClassifyConfig:
    general_below: float = 0.60      # best share below this -> "general"
    neighbours: int = 20             # knowledge-base passages that vote
    temperature: float = 0.05        # smaller: the closest passages decide more
    min_similarity: float = 0.70     # a best passage around this is "not really similar"

    def __post_init__(self) -> None:
        if not 0.0 <= self.general_below <= 1.0:
            raise ValueError(f"general_below must be between 0 and 1, got {self.general_below}")
        if self.neighbours < 1:
            raise ValueError(f"neighbours must be 1 or more, got {self.neighbours}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be above 0, got {self.temperature}")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> ClassifyConfig:
        """Settings from .env; a name that is not set keeps its default."""
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = (os.environ.get(var) or "").strip()
            if not raw:
                continue
            try:
                values[name] = int(raw) if name == "neighbours" else float(raw)
            except ValueError:
                kind = "a whole number" if name == "neighbours" else "a number"
                raise ValueError(f"{var} must be {kind}, got {raw!r}") from None
        return cls(**values)


@dataclass(frozen=True)
class Scores:
    shares: dict[Section, float]     # vote share per team section
    voters: int                      # distinct passages that voted
    unmatched: float = 1.0           # share of "nothing close enough"; all shares add to 1
    top_similarity: float | None = None

    @property
    def best(self) -> tuple[Section | None, float]:
        if not any(self.shares.values()):
            return None, 0.0
        section = max(TEAM_SECTIONS, key=lambda s: self.shares.get(s, 0.0))
        return section, self.shares[section]


@dataclass(frozen=True)
class ClauseSection:
    """The decision for one clause of the draft."""
    key: tuple                        # clause_key() of its chunks
    title: str                        # e.g. "Clause 4.2 - Service Levels"
    section: Section                  # what the clause is filed under (general if uncertain)
    best: Section | None              # the section with the highest share
    confidence: float                 # that share, 0-1
    shares: dict[Section, float]
    voters: int
    unmatched: float
    chunk_ids: list[str]
    reason: str                       # in words, for the report
    stray_parts: list[tuple[str, Section, float]] = field(default_factory=list)


def clause_key(chunk: Chunk) -> tuple:
    """Chunks under the same heading of the draft form one clause. A chunk with no heading
    at all (e.g. a title page) is its own clause."""
    path = tuple(chunk.metadata.heading_path)
    return path if path else ("#", chunk.metadata.chunk_id)


def clause_title(chunk: Chunk) -> str:
    m = chunk.metadata
    title = m.heading_path[-1] if m.heading_path else ""
    if m.clause_id:
        first, _, rest = title.partition(" ")
        title = rest if first == m.clause_id and rest else title
        return f"Clause {m.clause_id} - {title}" if title else f"Clause {m.clause_id}"
    return title or f"Untitled text (part {m.chunk_index + 1})"


class SectionClassifier:
    """Votes of similar knowledge-base passages decide a draft clause's section."""

    def __init__(self, store, config: ClassifyConfig | None = None,
                 doc_types: Sequence[DocType] | None = None) -> None:
        self.store = store
        self.config = config or ClassifyConfig()
        self.doc_types = tuple(doc_types) if doc_types else \
            tuple(t for t in DocType if t != DocType.CONTRACT_DRAFT)

    @property
    def pool_size(self) -> int:
        """Passages fetched per draft part: enough to vote AND to hand every section agent
        its share of candidates."""
        return max(self.config.neighbours * 2, 40)

    def scores(self, vector: Sequence[float], *, exclude_doc_id: str | None = None) -> Scores:
        """Search, then vote (used to measure the classifier on the knowledge base)."""
        hits = self.store.search(list(vector), k=self.config.neighbours * 2,
                                 sections=TEAM_SECTIONS, doc_types=self.doc_types,
                                 exclude_doc_id=exclude_doc_id)
        return self.vote(hits)

    def vote(self, hits: Sequence) -> Scores:
        """The section votes of a search result (best first). Passages of the knowledge base's
        own General part do not vote; identical passages vote once."""
        voters, seen = [], set()
        for h in hits:
            if h.chunk.metadata.section not in TEAM_SECTIONS:
                continue
            text = " ".join(h.chunk.text.split()).lower()
            if h.score <= 0 or text in seen:
                continue
            seen.add(text)
            voters.append(h)
            if len(voters) == self.config.neighbours:
                break
        if not voters:
            return Scores(dict.fromkeys(TEAM_SECTIONS, 0.0), 0)
        top, t = voters[0].score, self.config.temperature
        votes: dict[Section, float] = defaultdict(float)
        for h in voters:
            votes[h.chunk.metadata.section] += math.exp((h.score - top) / t)
        nothing = math.exp(min((self.config.min_similarity - top) / t, 50.0))
        total = sum(votes.values()) + nothing
        return Scores({s: votes[s] / total for s in TEAM_SECTIONS}, len(voters),
                      nothing / total, top)

    def classify(self, embedded, *, exclude_contract_id: str | None = None,
                 with_candidates: bool = False):
        """embedded: EmbeddedChunk list of one draft, document order.

        ONE search per draft part, over the whole knowledge base. Its result is used three
        times: the part's votes, the clause's decision (the average of its parts' votes) and
        - with with_candidates=True - the candidates handed to the section agents, so they
        need no second vector search.

        Returns (chunks with their section set, one decision per clause) and, with
        with_candidates, also {chunk id: search hits}.
        """
        pools: dict[str, list] = {}
        part_scores: dict[str, Scores] = {}
        for e in embedded:
            cid = e.chunk.metadata.chunk_id
            pools[cid] = self.store.search(list(e.vector), k=self.pool_size,
                                           doc_types=self.doc_types,
                                           exclude_contract_id=exclude_contract_id)
            part_scores[cid] = self.vote(pools[cid])

        groups: dict[tuple, list] = defaultdict(list)
        for e in embedded:
            groups[clause_key(e.chunk)].append(e)
        limit = self.config.general_below
        decisions: dict[tuple, ClauseSection] = {}
        for key, items in groups.items():
            parts = [part_scores[e.chunk.metadata.chunk_id] for e in items]
            sc = _average(parts)
            best, confidence = sc.best
            if best is None:
                section, reason = Section.GENERAL, "no similar passage in the knowledge base"
            elif confidence < limit:
                section = Section.GENERAL
                if sc.top_similarity is not None and sc.unmatched >= max(sc.shares.values()):
                    reason = (f"nothing in the knowledge base is close to it (closest passage "
                              f"{sc.top_similarity:.2f} similar)")
                else:
                    reason = (f"closest team is {best.value} at {confidence:.2f}, below "
                              f"{limit:.2f}")
            else:
                section, reason = best, f"{best.value} at {confidence:.2f}"
            stray = []
            if len(items) > 1:
                for e, part in zip(items, parts, strict=True):
                    own, own_conf = part.best
                    if own is not None and own != section and own_conf >= limit:
                        stray.append((e.chunk.metadata.chunk_id, own, own_conf))
            decisions[key] = ClauseSection(
                key=key, title=clause_title(items[0].chunk), section=section, best=best,
                confidence=confidence, shares=sc.shares, voters=sc.voters,
                unmatched=sc.unmatched,
                chunk_ids=[e.chunk.metadata.chunk_id for e in items], reason=reason,
                stray_parts=stray)

        relabelled = []
        for e in embedded:
            d = decisions[clause_key(e.chunk)]
            meta = e.chunk.metadata.model_copy(update={
                "section": d.section,
                "classification_method": ClassificationMethod.SEMANTIC_SIMILARITY,
                "classification_confidence": round(d.confidence, 4)})
            relabelled.append(type(e)(e.chunk.model_copy(update={"metadata": meta}),
                                      e.vector, e.embedding_text))
        if with_candidates:
            return relabelled, list(decisions.values()), pools
        return relabelled, list(decisions.values())


def _average(parts: Sequence[Scores]) -> Scores:
    """A clause's votes from its parts' votes (one part: exactly its votes).

    - Which team: the parts' team votes, each part weighted by how much it found
      (1 - its "nothing close enough" share). A short table row that finds little cannot
      outvote the paragraph above it that clearly matches.
    - How findable: the clause is as close to the knowledge base as its closest part, so its
      "nothing close enough" share is the smallest of its parts'.
    """
    if len(parts) == 1:
        return parts[0]
    weight = sum(1 - p.unmatched for p in parts)
    tops = [p.top_similarity for p in parts if p.top_similarity is not None]
    if weight <= 0:
        return Scores(dict.fromkeys(TEAM_SECTIONS, 0.0), 0)
    unmatched = min(p.unmatched for p in parts)
    shares = {s: (1 - unmatched) * sum(p.shares.get(s, 0.0) for p in parts) / weight
              for s in TEAM_SECTIONS}
    return Scores(shares, max(p.voters for p in parts), unmatched,
                  max(tops) if tops else None)


# ---------- Text for the reports ----------

def render_sections(decisions: Sequence[ClauseSection], team_names: dict,
                    general_below: float, width: int = 100) -> list[str]:
    """One line per clause: its team and confidence; the reason too when it is General."""
    import textwrap
    out = ["SECTION OF EACH CLAUSE", "-" * width]
    out += textwrap.wrap("Team each clause was linked to, by meaning, with the confidence "
                         f"(0 to 1). Below {general_below:.2f} a clause is General and is "
                         "compared with every team's documents.", width)
    out.append("")
    for d in decisions:
        team = team_names[d.section].split(" (")[0]
        out += textwrap.wrap(f"- {d.title}: {team} ({d.confidence:.2f})", width,
                             subsequent_indent="    ")
        if d.section == Section.GENERAL:
            out += textwrap.wrap(f"Reason: {d.reason}.", width, initial_indent="    ",
                                 subsequent_indent="    ")
    return out


# ---------- How good is it? ----------

def evaluate(store_config, config: ClassifyConfig, *, model_name: str, dimension: int,
             limit: int | None = None) -> dict:
    """Classify the knowledge base's own chunks, each with its whole document left out, and
    compare with the section their folder gave them."""
    from .vector_store import VectorStore, read_chunks
    items = [(c, v) for c, v in read_chunks(store_config, with_vectors=True)
             if c.metadata.section in TEAM_SECTIONS]
    if limit:
        step = max(1, len(items) // limit)
        items = items[::step][:limit]
    bands = [(0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7), (0.0, 0.6)]
    table = {b: [0, 0] for b in bands}                         # band -> [right, total]
    general = right = filed = 0
    confusion: Counter = Counter()
    with VectorStore(store_config, model_name=model_name, dimension=dimension) as store:
        clf = SectionClassifier(store, config)
        for c, v in items:
            best, conf = clf.scores(v, exclude_doc_id=c.metadata.doc_id).best
            truth = c.metadata.section
            band = next(b for b in bands if b[0] <= conf < b[1])
            table[band][1] += 1
            table[band][0] += best == truth
            if best is None or conf < config.general_below:
                general += 1
            else:
                filed += 1
                right += best == truth
                if best != truth:
                    confusion[(truth.value, best.value)] += 1
    return {"chunks": len(items), "bands": table, "general": general, "filed": filed,
            "right": right, "confusion": confusion}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.pipeline.classify",
                                     description="Measure the section classifier on the "
                                                 "knowledge base itself.")
    parser.add_argument("--limit", type=int, help="check only this many chunks (spread out)")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)
    from .embed import EmbedConfig
    from .vector_store import StoreError, VectorStoreConfig, read_chunks

    config = ClassifyConfig.from_env(args.env_file)
    store_config = VectorStoreConfig.from_env(args.env_file)
    try:
        sample = read_chunks(store_config, with_vectors=True)
    except StoreError as exc:
        print(f"Cannot read the knowledge base: {exc}", file=sys.stderr)
        return 1
    if not sample:
        print("The knowledge base is empty: run the ingestion first.", file=sys.stderr)
        return 1
    model = EmbedConfig.from_env(args.env_file).model_name
    result = evaluate(store_config, config, model_name=model, dimension=len(sample[0][1]),
                      limit=args.limit)
    print(f"Checked {result['chunks']} knowledge-base chunk(s); each one's own document was "
          "left out, so it had to be recognised from other documents.\n")
    print(f"{'Confidence':<14}{'Chunks':>8}{'Right':>8}{'Accuracy':>10}")
    for (low, high), (ok, total) in result["bands"].items():
        label = f"{low:.1f}-{min(high, 1.0):.1f}"
        acc = f"{ok / total:.0%}" if total else "-"
        print(f"{label:<14}{total:>8}{ok:>8}{acc:>10}")
    filed = result["filed"]
    print(f"\nAt CLASSIFY_GENERAL_BELOW={config.general_below:.2f}: {filed} filed under a "
          f"team, {result['general']} General.")
    if filed:
        print(f"Of those filed under a team, {result['right'] / filed:.0%} were right.")
    for (truth, guess), n in result["confusion"].most_common(5):
        print(f"  {n} {truth} chunk(s) were taken for {guess}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
