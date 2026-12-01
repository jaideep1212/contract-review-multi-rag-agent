"""vector_store.py - piece 4 of the pipeline: store knowledge-base vectors, search them.

    parse ──► chunk ──► embed ──► vector_store.replace_documents()   (ingestion)
                                  vector_store.search()  ◄── retrieve (draft review)

Qdrant in local mode: an embedded database in a folder (VECTOR_STORE_PATH), no server,
no network. The same code works against a Qdrant server later (VectorStoreConfig.url).

Rules enforced here:
  - Only the knowledge base is stored. Draft chunks are refused - drafts stay in memory.
  - One embedding model per collection. Every point records its model; opening a collection
    with another model, or another vector size, fails instead of mixing incomparable vectors.
  - Re-ingesting a document replaces ALL its old chunks (delete by doc_id, then insert).
    Chunk IDs depend on position, so an inserted paragraph changes every later ID - a plain
    upsert would leave the old chunks behind as duplicates.
  - Search filters run inside the database: section, document type, contract to exclude.
"""
from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from contract_review.common.models import Chunk, ChunkMetadata, DocType, Section

from .embed import EmbeddedChunk

__all__ = ["SearchHit", "StoreError", "VectorStore", "VectorStoreConfig", "read_chunks"]

ENV_NAMES = {"path": "VECTOR_STORE_PATH", "collection": "VECTOR_COLLECTION",
             "url": "VECTOR_STORE_URL"}
INDEXED_FIELDS = ("doc_id", "section", "doc_type", "contract_id", "element_type", "clause_id")
MODEL_FIELD = "embedding_model"
_ID_NAMESPACE = uuid.UUID("6f2a4c1e-6a0b-4f7e-9a51-3b2a8c0d9e11")   # chunk_id -> point id


@dataclass(frozen=True)
class VectorStoreConfig:
    path: Path = Path(".qdrant")          # local mode folder (not committed)
    collection: str = "contract_kb"
    url: str | None = None                # a Qdrant server instead of the folder, later

    def __post_init__(self) -> None:
        if not self.collection.strip():
            raise ValueError("collection must not be empty")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> VectorStoreConfig:
        """Settings from .env (VECTOR_STORE_PATH, ...); a name that is not set keeps its
        default. Real environment variables win over the file."""
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = (os.environ.get(var) or "").strip()
            if raw:
                values[name] = Path(raw) if name == "path" else raw
        return cls(**values)


class StoreError(RuntimeError):
    """The store refused an operation. The message says why."""


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float                          # cosine similarity, 1.0 = same direction


class VectorStore:
    """One collection of knowledge-base chunks for one embedding model."""

    def __init__(self, config: VectorStoreConfig, *, model_name: str, dimension: int,
                 client=None) -> None:
        self.config = config
        self.model_name = model_name
        self.dimension = dimension
        self._client = client or self._connect(config)
        self._lock = threading.Lock()      # several agents share one local database
        try:
            self._ensure_collection()
        except Exception:
            self._client.close()           # never leave the folder locked after a refusal
            raise

    @classmethod
    def for_embedder(cls, config: VectorStoreConfig, embedder) -> VectorStore:
        """The usual way to open the store: model and vector size come from the Embedder."""
        return cls(config, model_name=embedder.model_name, dimension=embedder.dimension)

    # ---------- write ----------

    def replace_documents(self, embedded: Iterable[EmbeddedChunk]) -> int:
        """Store the chunks of one or more documents, removing each document's old chunks
        first. Returns the number of chunks stored."""
        items = list(embedded)
        if not items:
            return 0
        drafts = {e.chunk.metadata.doc_id for e in items
                  if e.chunk.metadata.doc_type == DocType.CONTRACT_DRAFT}
        if drafts:
            raise StoreError(f"draft chunks are never stored (documents: {sorted(drafts)}): "
                             "drafts are reviewed in memory only")
        bad = [e.chunk.metadata.chunk_id for e in items if len(e.vector) != self.dimension]
        if bad:
            raise StoreError(f"{len(bad)} vector(s) have the wrong size for this collection "
                             f"({self.dimension}): first chunk {bad[0]}")

        from qdrant_client import models
        for doc_id in sorted({e.chunk.metadata.doc_id for e in items}):
            self.delete_document(doc_id)
        points = [models.PointStruct(id=_point_id(e.chunk.metadata.chunk_id),
                                     vector=e.vector, payload=self._payload(e))
                  for e in items]
        for i in range(0, len(points), 256):
            self._client.upsert(self.config.collection, points=points[i:i + 256], wait=True)
        return len(points)

    def delete_document(self, doc_id: str) -> None:
        from qdrant_client import models
        self._client.delete(self.config.collection, wait=True,
                            points_selector=models.FilterSelector(filter=_match(doc_id=doc_id)))

    # ---------- read ----------

    def search(self, vector: list[float], *, k: int = 5,
               sections: Iterable[Section] | None = None,
               doc_types: Iterable[DocType] | None = None,
               exclude_contract_id: str | None = None,
               exclude_doc_id: str | None = None,
               min_score: float | None = None) -> list[SearchHit]:
        """The k most similar chunks, best first, filtered inside the database.

        sections / doc_types: keep only these (None = all).
        exclude_contract_id: leave out one contract, e.g. the draft's own earlier versions.
        exclude_doc_id: leave out one document (measuring the section classifier fairly).
        """
        if len(vector) != self.dimension:
            raise StoreError(f"query vector has size {len(vector)}, collection uses "
                             f"{self.dimension}")
        from qdrant_client import models
        must, must_not = [], []
        if sections is not None:
            must.append(models.FieldCondition(key="section", match=models.MatchAny(
                any=[Section(s).value for s in sections])))
        if doc_types is not None:
            must.append(models.FieldCondition(key="doc_type", match=models.MatchAny(
                any=[DocType(d).value for d in doc_types])))
        if exclude_contract_id is not None:
            must_not.append(models.FieldCondition(
                key="contract_id", match=models.MatchValue(value=exclude_contract_id)))
        if exclude_doc_id is not None:
            must_not.append(models.FieldCondition(
                key="doc_id", match=models.MatchValue(value=exclude_doc_id)))
        query_filter = models.Filter(must=must, must_not=must_not) if must or must_not else None
        with self._lock:
            result = self._client.query_points(self.config.collection, query=vector, limit=k,
                                               query_filter=query_filter, with_payload=True,
                                               score_threshold=min_score)
        return [SearchHit(_chunk_from_payload(p.payload), float(p.score))
                for p in result.points]

    def chunks(self, section: Section | None = None) -> list[Chunk]:
        """Every stored chunk (optionally one section), document order - no vectors."""
        flt = _match(section=section.value) if section else None
        with self._lock:
            items = _scroll(self._client, self.config.collection, flt, with_vectors=False)
        return _ordered(items, with_vectors=False)

    def vectors(self, chunk_ids: Iterable[str]) -> dict[str, list[float]]:
        """Stored vectors of these chunks, by chunk id."""
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        with self._lock:
            points = self._client.retrieve(self.config.collection,
                                           ids=[_point_id(c) for c in ids],
                                           with_payload=["chunk_id"], with_vectors=True)
        return {p.payload["chunk_id"]: list(p.vector) for p in points}

    def count(self, doc_id: str | None = None) -> int:
        flt = _match(doc_id=doc_id) if doc_id else None
        return self._client.count(self.config.collection, count_filter=flt, exact=True).count

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> VectorStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------- internals ----------

    @staticmethod
    def _connect(config: VectorStoreConfig):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise StoreError("qdrant-client is not installed: pip install qdrant-client") \
                from exc
        if config.url:
            return QdrantClient(url=config.url)
        Path(config.path).mkdir(parents=True, exist_ok=True)
        try:
            return QdrantClient(path=str(config.path))
        except RuntimeError as exc:                    # folder locked by another process
            raise StoreError(f"{config.path} is in use by another program: local mode "
                             "allows one process at a time") from exc

    def _ensure_collection(self) -> None:
        from qdrant_client import models
        name = self.config.collection
        if not self._client.collection_exists(name):
            self._client.create_collection(name, vectors_config=models.VectorParams(
                size=self.dimension, distance=models.Distance.COSINE))
            if self.config.url:                        # indexes only work on a Qdrant server
                for key in INDEXED_FIELDS:
                    self._client.create_payload_index(name, key,
                                                      models.PayloadSchemaType.KEYWORD)
            return
        size = self._client.get_collection(name).config.params.vectors.size
        if size != self.dimension:
            raise StoreError(f"collection '{name}' holds {size}-dimensional vectors, the model "
                             f"gives {self.dimension}: use another VECTOR_COLLECTION or "
                             "re-ingest the knowledge base")
        points, _ = self._client.scroll(name, limit=1, with_payload=[MODEL_FIELD])
        stored = points[0].payload.get(MODEL_FIELD) if points else None
        if stored is not None and stored != self.model_name:
            raise StoreError(f"collection '{name}' was built with {stored}, not "
                             f"{self.model_name}: vectors of different models cannot be "
                             "compared - use another VECTOR_COLLECTION or re-ingest")

    def _payload(self, e: EmbeddedChunk) -> dict:
        payload = e.chunk.to_vector_metadata()
        payload["text"] = e.chunk.text
        payload[MODEL_FIELD] = self.model_name
        return payload


def read_chunks(config: VectorStoreConfig, *, section: Section | None = None,
                batch: int = 512, with_vectors: bool = False):
    """Every stored chunk (optionally one section), without vectors and without the model.

    Read-only: a missing store or collection is an error, never created. Sorted by file and
    position, so the chunks read in document order. with_vectors=True gives (chunk, vector)
    pairs instead of chunks.
    """
    if not config.url and not Path(config.path).exists():
        raise StoreError(f"no vector store at {config.path}: run the ingestion first")
    client = VectorStore._connect(config)
    try:
        if not client.collection_exists(config.collection):
            raise StoreError(f"collection '{config.collection}' does not exist in "
                             f"{config.url or config.path}: run the ingestion first")
        flt = _match(section=section.value) if section else None
        items = _scroll(client, config.collection, flt, with_vectors=with_vectors, batch=batch)
    finally:
        client.close()
    return _ordered(items, with_vectors=with_vectors)


def _scroll(client, collection: str, flt, *, with_vectors: bool, batch: int = 512) -> list:
    out, offset = [], None
    while True:
        points, offset = client.scroll(collection, scroll_filter=flt, limit=batch,
                                       offset=offset, with_payload=True,
                                       with_vectors=with_vectors)
        out += [(_chunk_from_payload(p.payload), list(p.vector)) if with_vectors
                else _chunk_from_payload(p.payload) for p in points]
        if offset is None:
            return out


def _ordered(items: list, *, with_vectors: bool) -> list:
    def order(item):
        c = item[0] if with_vectors else item
        return c.metadata.source_file, c.metadata.chunk_index
    return sorted(items, key=order)


def _point_id(chunk_id: str) -> str:
    """Qdrant needs a UUID or integer id: derived from the chunk id, so it is stable too."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def _match(**conditions):
    from qdrant_client import models
    return models.Filter(must=[models.FieldCondition(key=k, match=models.MatchValue(value=v))
                               for k, v in conditions.items()])


def _chunk_from_payload(payload: dict) -> Chunk:
    """Rebuild the Chunk from what was stored (the reverse of Chunk.to_vector_metadata)."""
    data = {k: v for k, v in payload.items() if k not in ("text", MODEL_FIELD)}
    path = data.get("heading_path") or ""
    data["heading_path"] = path.split(" > ") if path else []
    return Chunk(text=payload["text"], metadata=ChunkMetadata.model_validate(data))
