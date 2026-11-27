"""embed.py - piece 3 of the pipeline: chunks -> vectors.

    parse ──► chunk ──► embed ──► vector_store (ingestion)
                                  └──► retrieve   (draft review)

Model: BAAI/bge-small-en-v1.5 (384 dimensions), run locally with sentence-transformers.
The first run downloads it from Hugging Face (~130 MB); after that it works offline.

Decisions:
  - What is embedded: "<heading path> | <chunk text>". A short clause alone says little;
    with "4 Service Terms > 4.2 Service Levels" in front, its vector knows what it is about.
  - Draft clauses and knowledge-base clauses are compared clause-to-clause (symmetric), so both
    are embedded the SAME way by embed_chunks(), without BGE's search instruction. The
    instruction is only used by embed_query(), for short typed questions.
  - Vectors are normalised (length 1): cosine similarity = dot product in the vector store.
  - Cache by (model, exact text): unchanged chunks are never embedded twice. In memory by
    default (drafts); on disk only when asked (persist=True, knowledge-base ingestion).
  - A chunk longer than the model reads (512 tokens) is logged - the end would be ignored.

The Embedder also offers embed_documents()/embed_query(), the two methods LangChain expects
from an embeddings object, so it can be handed to a LangChain vector store directly.
"""
from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from contract_review.common.models import Chunk

__all__ = ["EmbedConfig", "EmbedError", "EmbeddedChunk", "Embedder", "embedding_text"]

log = logging.getLogger(__name__)

# Names in .env (or real environment variables, which win over .env).
ENV_NAMES = {
    "model_name": "EMBED_MODEL",
    "batch_size": "EMBED_BATCH_SIZE",
    "device": "EMBED_DEVICE",
    "context_prefix": "EMBED_CONTEXT_PREFIX",
    "cache_dir": "EMBED_CACHE_DIR",
}
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# ---------- Config ----------

@dataclass(frozen=True)
class EmbedConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32                 # chunks per model call; lower it if memory is tight
    device: str = "cpu"                  # "cuda" with an NVIDIA GPU
    context_prefix: bool = True          # put the heading path in front of the text
    cache_dir: Path | None = None        # on-disk vector cache (knowledge base); None = memory
    query_instruction: str = BGE_QUERY_INSTRUCTION

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be 1 or more, got {self.batch_size}")
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> EmbedConfig:
        """Settings from .env (EMBED_MODEL, ...); a name that is not set keeps its default.
        Real environment variables win over the file."""
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = os.environ.get(var)
            if raw is None or not raw.strip():
                continue
            raw = raw.strip()
            if name == "batch_size":
                if not raw.isdigit():
                    raise ValueError(f"{var} must be a whole number, got {raw!r}")
                values[name] = int(raw)
            elif name == "context_prefix":
                if raw.lower() not in ("true", "false", "1", "0", "yes", "no"):
                    raise ValueError(f"{var} must be true or false, got {raw!r}")
                values[name] = raw.lower() in ("true", "1", "yes")
            elif name == "cache_dir":
                values[name] = Path(raw)
            else:
                values[name] = raw
        return cls(**values)


class EmbedError(RuntimeError):
    """The model could not be loaded or run. The message says why and what to do."""


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: Chunk
    vector: list[float]
    embedding_text: str      # exactly what the model saw (heading path + text)


def embedding_text(chunk: Chunk, context_prefix: bool = True) -> str:
    """The text the model embeds for a chunk: heading path in front of the chunk text."""
    path = " > ".join(chunk.metadata.heading_path)
    return f"{path} | {chunk.text}" if context_prefix and path else chunk.text


# ---------- Cache ----------

class _VectorCache:
    """(model, text) -> vector. Always in memory; also in an SQLite file when a folder is given."""

    def __init__(self, folder: Path | None) -> None:
        self._memory: dict[str, list[float]] = {}
        self._db: sqlite3.Connection | None = None
        if folder is not None:
            Path(folder).mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(Path(folder) / "vectors.sqlite")
            self._db.execute("CREATE TABLE IF NOT EXISTS vectors "
                             "(key TEXT PRIMARY KEY, model TEXT, vector BLOB)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\0{text}".encode()).hexdigest()

    def get(self, keys: list[str]) -> dict[str, list[float]]:
        found = {k: self._memory[k] for k in keys if k in self._memory}
        missing = [k for k in keys if k not in found]
        if self._db is not None and missing:
            import numpy as np
            for i in range(0, len(missing), 500):              # SQLite parameter limit
                part = missing[i:i + 500]
                rows = self._db.execute(
                    f"SELECT key, vector FROM vectors WHERE key IN ({','.join('?' * len(part))})",
                    part).fetchall()
                for k, blob in rows:
                    found[k] = self._memory[k] = np.frombuffer(blob, dtype=np.float32).tolist()
        return found

    def put(self, model: str, items: dict[str, list[float]], persist: bool) -> None:
        self._memory.update(items)
        if persist and self._db is not None and items:
            import numpy as np
            self._db.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                [(k, model, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()])
            self._db.commit()


# ---------- Embedder ----------

@dataclass
class Embedder:
    """Loads the model once (on first use) and embeds chunks, texts and queries.

    model: pass a ready model (tests); normally None and the configured one is loaded.
    """
    config: EmbedConfig = field(default_factory=EmbedConfig)
    model: object | None = None

    def __post_init__(self) -> None:
        self._cache = _VectorCache(self.config.cache_dir)
        self.truncated: list[str] = []      # chunk ids of the last call that were too long

    # --- model
    def _model(self):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbedError("sentence-transformers is not installed: "
                                 "pip install -e '.[hf]'") from exc
            try:
                self.model = SentenceTransformer(self.config.model_name,
                                                 device=self.config.device)
            except Exception as exc:
                raise EmbedError(
                    f"could not load {self.config.model_name}: the first run needs internet "
                    "access to huggingface.co (later runs use the local copy). "
                    f"({type(exc).__name__}: {str(exc)[:200]})") from exc
        return self.model

    @property
    def model_name(self) -> str:
        return self.config.model_name

    @property
    def dimension(self) -> int:
        """Vector length - the vector store's collection must be created with it."""
        model = self._model()
        get = getattr(model, "get_embedding_dimension", None) or \
            model.get_sentence_embedding_dimension
        return int(get())

    # --- public
    def embed_chunks(self, chunks: list[Chunk], *, persist: bool = False) -> list[EmbeddedChunk]:
        """Embed chunks (knowledge base AND drafts - the same way). persist=True also keeps the
        vectors in the on-disk cache: use it for knowledge-base ingestion, never for drafts."""
        texts = [embedding_text(c, self.config.context_prefix) for c in chunks]
        self.truncated = [c.metadata.chunk_id for c, t in zip(chunks, texts, strict=True)
                          if self._too_long(t)]
        for chunk_id in self.truncated:
            log.warning("chunk %s is longer than the model reads: its end is ignored "
                        "(lower CHUNK_MAX_WORDS)", chunk_id)
        vectors = self._embed(texts, persist=persist)
        return [EmbeddedChunk(c, v, t) for c, v, t in zip(chunks, vectors, texts, strict=True)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Plain texts, embedded like chunks (LangChain's method name)."""
        return self._embed(list(texts), persist=False)

    def embed_query(self, text: str) -> list[float]:
        """A short typed question, with BGE's search instruction (LangChain's method name).
        Not for draft clauses - those go through embed_chunks()."""
        return self._embed([self.config.query_instruction + text], persist=False)[0]

    # --- internals
    def _embed(self, texts: list[str], *, persist: bool) -> list[list[float]]:
        keys = [_VectorCache.key(self.model_name, t) for t in texts]
        known = self._cache.get(keys)
        todo = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}  # unique
        if todo:
            new_vectors = self._encode(list(todo.values()))
            fresh = dict(zip(todo, new_vectors, strict=True))
            self._cache.put(self.model_name, fresh, persist)
            known.update(fresh)
        return [known[k] for k in keys]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._model()
        try:
            vectors = model.encode(texts, batch_size=self.config.batch_size,
                                   normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False)
        except Exception as exc:
            raise EmbedError(f"embedding failed: {type(exc).__name__}: {exc}") from exc
        return [list(map(float, v)) for v in vectors]

    def _too_long(self, text: str) -> bool:
        model = self._model()
        tokenizer = getattr(model, "tokenizer", None)
        limit = getattr(model, "max_seq_length", None)
        if tokenizer is None or not limit:
            return False
        return len(tokenizer(text, add_special_tokens=True)["input_ids"]) > limit
