"""draft_store.py - the reviewed drafts' vectors, kept for the negotiation agent.

    review:       master agent ──► DraftStore.save_review()   (one review = one review id)
    negotiation:  negotiation agent ──► DraftStore.load_review() ──► compare with the final
                                                                    Word contract

A second Qdrant folder in local mode (DRAFT_STORE_PATH, default .qdrant_drafts), separate from
the knowledge base (VECTOR_STORE_PATH): drafts and knowledge base never mix, and each folder
can be open in its own program (local mode allows one program per folder).

Every point is one draft part with its vector and what the final-contract step and the
negotiation agent need without the report: clause, section, headings, text, table layout and
its place in the draft. Reviewed parts have the report's ids (P1, P2, ...); the template's
fixed sections (1 and 6, section "fixed") are kept as F1, F2, ... - they are not in the
report, and the final contract takes them from here. Every point also records the review it
belongs to, the draft file (name and SHA-256), when it was reviewed and the embedding model -
vectors of another model cannot be compared.

These are vectors and text of a confidential draft: the folder is not committed (.gitignore),
and a closed review is removed with
    python -m contract_review.agents.negotiation_agent --delete-review <review id>
"""
from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

__all__ = ["DraftPart", "DraftStore", "DraftStoreConfig", "ReviewInfo", "StoreError",
           "file_sha256", "new_review_id", "parts_from_report"]

ENV_NAMES = {"path": "DRAFT_STORE_PATH", "collection": "DRAFT_COLLECTION"}
_ID_NAMESPACE = uuid.UUID("0b8f3d52-2c4e-4c3a-9d1e-7a6b5f4e3d21")   # review + chunk -> point


@dataclass(frozen=True)
class DraftStoreConfig:
    path: Path = Path(".qdrant_drafts")   # local mode folder (not committed)
    collection: str = "contract_drafts"
    enabled: bool = True                  # DRAFT_STORE_ENABLED=false: the review keeps nothing

    def __post_init__(self) -> None:
        if not self.collection.strip():
            raise ValueError("collection must not be empty")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> DraftStoreConfig:
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = (os.environ.get(var) or "").strip()
            if raw:
                values[name] = Path(raw) if name == "path" else raw
        raw = (os.environ.get("DRAFT_STORE_ENABLED") or "").strip().lower()
        if raw:
            values["enabled"] = raw not in ("0", "false", "no", "off")
        return cls(**values)


@dataclass(frozen=True)
class ReviewInfo:
    review_id: str                        # '<draft>_<yyyymmdd-hhmmss>'
    draft_file: str
    draft_sha256: str
    report_file: str                      # the review report written at the same time
    created: str                          # ISO time of the review
    embedding_model: str
    dimension: int
    parts: int = 0


@dataclass
class DraftPart:
    part_id: str                          # 'P12', as in the review report
    chunk_id: str
    clause: str                           # 'Clause 6.1 - Schedules'
    clause_key: str                       # the heading path: parts of one clause share it
    section: str                          # the master agent's section: service, legal, ...
    headings: list[str]
    element_type: str                     # text / list / table_row / image
    text: str
    layout: dict | None = None            # table row: header and cells
    vector: list[float] = field(default_factory=list)
    position: int = 0                     # place in the draft (chunk index)

    @property
    def fixed(self) -> bool:
        """A part of a fixed template section (1, 6): copied, not reviewed."""
        return self.section == "fixed"

    @property
    def order(self) -> int:
        return self.position


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class StoreError(RuntimeError):
    """The draft store refused an operation. The message says why."""


class DraftStore:
    """One collection of draft parts, grouped by review id, for one embedding model."""

    def __init__(self, config: DraftStoreConfig, *, model_name: str | None, dimension: int,
                 client=None) -> None:
        self.config, self.model_name, self.dimension = config, model_name, dimension
        self._client = client or self._connect(config)
        try:
            self._ensure_collection()
        except Exception:
            self._client.close()
            raise

    @classmethod
    def for_embedder(cls, config: DraftStoreConfig, embedder) -> DraftStore:
        return cls(config, model_name=embedder.model_name, dimension=embedder.dimension)

    @classmethod
    def reader(cls, config: DraftStoreConfig) -> DraftStore:
        """Open the store only to read text (the final-contract step): no embedding model
        needed, so no model check either."""
        client = cls._connect(config)
        try:
            if not client.collection_exists(config.collection):
                raise StoreError(f"the draft store {config.path} is empty: run the review "
                                 "first")
            size = client.get_collection(config.collection).config.params.vectors.size
        except Exception:
            client.close()
            raise
        return cls(config, model_name=None, dimension=size, client=client)

    # ---------- write ----------

    def save_review(self, info: ReviewInfo, parts: list[DraftPart]) -> int:
        """Store one review's parts (an earlier save of the same review id is replaced)."""
        bad = [p.part_id for p in parts if len(p.vector) != self.dimension]
        if bad:
            raise StoreError(f"{len(bad)} vector(s) do not have {self.dimension} dimensions: "
                             f"first part {bad[0]}")
        if info.embedding_model != self.model_name:
            raise StoreError(f"the review was embedded with {info.embedding_model}, this "
                             f"store holds {self.model_name}")
        from qdrant_client import models
        self.delete_review(info.review_id)
        head = {**info.__dict__, "parts": len(parts)}
        points = [models.PointStruct(
            id=str(uuid.uuid5(_ID_NAMESPACE, f"{info.review_id}|{p.chunk_id}")),
            vector=p.vector,
            payload={**head, "part_id": p.part_id, "chunk_id": p.chunk_id, "clause": p.clause,
                     "clause_key": p.clause_key, "section": p.section,
                     "headings": p.headings, "element_type": p.element_type,
                     "text": p.text, "layout": p.layout, "position": p.position})
            for p in parts]
        for i in range(0, len(points), 256):
            self._client.upsert(self.config.collection, points=points[i:i + 256], wait=True)
        return len(points)

    def delete_review(self, review_id: str) -> int:
        """Remove every part of one review; returns how many there were."""
        from qdrant_client import models
        flt = _review(review_id)
        n = self._client.count(self.config.collection, count_filter=flt, exact=True).count
        if n:
            self._client.delete(self.config.collection, wait=True,
                                points_selector=models.FilterSelector(filter=flt))
        return n

    # ---------- read ----------

    def reviews(self) -> list[ReviewInfo]:
        """Every stored review, newest first."""
        found: dict[str, ReviewInfo] = {}
        offset = None
        keys = list(ReviewInfo.__dataclass_fields__)
        while True:
            points, offset = self._client.scroll(self.config.collection, limit=512,
                                                 offset=offset, with_payload=keys)
            for p in points:
                rid = p.payload["review_id"]
                if rid not in found:
                    found[rid] = ReviewInfo(**{k: p.payload.get(k) for k in keys})
            if offset is None:
                break
        return sorted(found.values(), key=lambda r: r.created, reverse=True)

    def load_review(self, review_id: str) -> tuple[ReviewInfo, list[DraftPart]]:
        """One review's parts with their vectors, in the draft's order."""
        points, offset = [], None
        while True:
            batch, offset = self._client.scroll(self.config.collection, limit=512,
                                                offset=offset, with_payload=True,
                                                with_vectors=True,
                                                scroll_filter=_review(review_id))
            points += batch
            if offset is None:
                break
        if not points:
            raise StoreError(f"no review '{review_id}' in {self.config.path}: run the review "
                             "first, or list the stored reviews with --list-reviews")
        first = points[0].payload
        info = ReviewInfo(**{k: first.get(k) for k in ReviewInfo.__dataclass_fields__})
        if self.model_name is not None and info.embedding_model != self.model_name:
            raise StoreError(f"review '{review_id}' was embedded with {info.embedding_model}, "
                             f"EMBED_MODEL is {self.model_name}: the final contract must be "
                             "embedded with the same model - set EMBED_MODEL back")
        parts = [DraftPart(part_id=p.payload["part_id"], chunk_id=p.payload["chunk_id"],
                           clause=p.payload["clause"], clause_key=p.payload["clause_key"],
                           section=p.payload["section"], headings=p.payload["headings"],
                           element_type=p.payload["element_type"], text=p.payload["text"],
                           layout=p.payload.get("layout"), vector=list(p.vector),
                           position=int(p.payload.get("position") or 0))
                 for p in points]
        return info, sorted(parts, key=lambda p: p.position)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> DraftStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------- internals ----------

    @staticmethod
    def _connect(config: DraftStoreConfig):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise StoreError("qdrant-client is not installed: pip install qdrant-client") \
                from exc
        Path(config.path).mkdir(parents=True, exist_ok=True)
        try:
            return QdrantClient(path=str(config.path))
        except RuntimeError as exc:
            raise StoreError(f"{config.path} is in use by another program: local mode "
                             "allows one process at a time") from exc

    def _ensure_collection(self) -> None:
        from qdrant_client import models
        name = self.config.collection
        if not self._client.collection_exists(name):
            self._client.create_collection(name, vectors_config=models.VectorParams(
                size=self.dimension, distance=models.Distance.COSINE))
            return
        size = self._client.get_collection(name).config.params.vectors.size
        if size != self.dimension:
            raise StoreError(f"the draft store holds {size}-dimensional vectors, the model "
                             f"gives {self.dimension}: use another DRAFT_COLLECTION")


def _review(review_id: str):
    from qdrant_client import models
    return models.Filter(must=[models.FieldCondition(key="review_id",
                                                     match=models.MatchValue(value=review_id))])


def new_review_id(draft: str | Path, now: datetime | None = None) -> str:
    return f"{Path(draft).stem}_{(now or datetime.now()):%Y%m%d-%H%M%S}"


def parts_from_report(doc: dict, vectors: dict[str, list[float]], *,
                      fixed: list | None = None) -> list[DraftPart]:
    """The draft parts of a review report document (every sheet), with their vectors, and
    the fixed template parts (Chunk objects, not in the report) as F1, F2, ..."""
    out = []
    for sheet in doc["sheets"]:
        for row in sheet["rows"]:
            vector = vectors.get(row.get("chunk_id", ""))
            if vector is None:
                continue
            headings = list(row.get("headings") or [])
            out.append(DraftPart(
                part_id=row["id"], chunk_id=row["chunk_id"], clause=row["clause"],
                clause_key=" > ".join(headings) or f"#{row['chunk_id']}",
                section=(row.get("filed_under") or {}).get("section") or "general",
                headings=headings, element_type=row.get("part") or "text",
                text=row["draft_text"], layout=row.get("layout"), vector=list(vector),
                position=int(row.get("position") or 0)))
    from types import SimpleNamespace

    from contract_review.retrieval.report_document import clause_name, layout, tidy_text
    for i, c in enumerate(fixed or [], start=1):
        vector = vectors.get(c.metadata.chunk_id)
        if vector is None:
            continue
        headings = list(c.metadata.heading_path)
        out.append(DraftPart(
            part_id=f"F{i}", chunk_id=c.metadata.chunk_id,
            clause=clause_name(SimpleNamespace(draft=c)),
            clause_key=" > ".join(headings) or f"#{c.metadata.chunk_id}", section="fixed",
            headings=headings, element_type=c.metadata.element_type.value,
            text=tidy_text(c.text), layout=layout(c.metadata), vector=list(vector),
            position=c.metadata.chunk_index))
    return sorted(out, key=lambda p: p.position)
