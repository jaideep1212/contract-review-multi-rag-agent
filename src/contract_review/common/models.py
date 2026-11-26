"""Shared data models for ingestion and retrieval.

Every chunk in the vector store follows ChunkMetadata. Retrieval filters on these
field names, so treat any change here as a schema change (bump SCHEMA_VERSION).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from langchain_core.documents import Document

SCHEMA_VERSION = "1.0"


# ---------- Enums: the only allowed values ----------

class Section(str, Enum):
    GENERAL = "general"
    LEGAL = "legal"
    MANUFACTURING = "manufacturing"
    SERVICE = "service"
    SUSTAINABILITY = "sustainability"


class DocType(str, Enum):
    CONTRACT_DRAFT = "contract_draft"
    PREVIOUS_VERSION = "previous_version"
    SIGNED_CONTRACT = "signed_contract"
    REVIEW_COMMENT = "review_comment"
    TECHNICAL_DOC = "technical_doc"


class ClassificationMethod(str, Enum):
    HEADING_RULE = "heading_rule"            # deterministic: section heading matched
    CLAUSE_NUMBER_RULE = "clause_number_rule"  # deterministic: clause number matched
    DOCUMENT_MAPPING = "document_mapping"    # deterministic: whole supporting doc mapped
    LLM_FALLBACK = "llm_fallback"            # AI: only when no rule matched
    DEFAULT_GENERAL = "default_general"      # nothing matched -> general


class ElementType(str, Enum):
    TEXT = "text"
    LIST = "list"
    TABLE = "table"


class LinkType(str, Enum):
    VERSION_OF = "version_of"                # previous version <-> draft, same clause
    COMMENT_ON = "comment_on"                # review comment -> clause
    EXPLICIT_REF = "explicit_ref"            # shared identifier (spec no., standard)
    HISTORICAL_REVIEW = "historical_review"  # reviewer cited this doc for this clause
    SEMANTIC = "semantic"                    # similarity fallback


# ---------- ID helpers ----------

def stable_hash(*parts: str, length: int = 16) -> str:
    """Deterministic short hash: same input always gives the same ID."""
    joined = "\x1f".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:length]


def make_doc_id(relative_path: str) -> str:
    """Doc ID from the path relative to the input folder (OS- and case-independent)."""
    return stable_hash(relative_path.replace("\\", "/").lower())


# ---------- Chunk ----------

class ChunkMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Identity
    chunk_id: str
    doc_id: str
    source_file: str
    chunk_index: int = Field(ge=0)
    content_hash: str

    # Document context
    doc_type: DocType
    contract_id: str | None = None
    version: int | None = Field(default=None, ge=1)

    # Section: exactly one value per chunk, enforced by the type
    section: Section
    classification_method: ClassificationMethod
    classification_confidence: float = Field(ge=0.0, le=1.0)

    # Structure (keeps hierarchy context)
    clause_id: str | None = None          # e.g. "4.2.1"
    parent_clause_id: str | None = None   # e.g. "4.2"
    heading_path: list[str] = Field(default_factory=list)  # ["Service", "Availability"]
    element_type: ElementType
    page_number: int | None = None

    # Provenance
    run_id: str
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    schema_version: str = SCHEMA_VERSION

    @model_validator(mode="after")
    def _check_consistency(self) -> ChunkMetadata:
        if (self.classification_method == ClassificationMethod.DEFAULT_GENERAL
                and self.section != Section.GENERAL):
            raise ValueError("DEFAULT_GENERAL classification must have section 'general'")
        if self.doc_type == DocType.PREVIOUS_VERSION and self.version is None:
            raise ValueError("previous_version chunks must have a version number")
        return self


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    metadata: ChunkMetadata

    @classmethod
    def create(cls, text: str, *, doc_id: str, chunk_index: int, **metadata) -> Chunk:
        """Build a chunk with deterministic IDs, so re-ingestion upserts instead of duplicating."""
        content_hash = stable_hash(text)
        chunk_id = stable_hash(doc_id, str(chunk_index), content_hash)
        return cls(
            text=text,
            metadata=ChunkMetadata(
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                content_hash=content_hash,
                **metadata,
            ),
        )

    def to_vector_metadata(self) -> dict:
        """Flat, JSON-safe metadata that every vector store accepts.

        Enums -> strings, datetime -> ISO string, None removed (Pinecone rejects nulls),
        heading_path joined (not every store supports nested lists).
        """
        flat = self.metadata.model_dump(mode="json", exclude_none=True)
        flat["heading_path"] = " > ".join(self.metadata.heading_path)
        return flat

    def to_langchain(self) -> Document:
        from langchain_core.documents import Document
        return Document(
            id=self.metadata.chunk_id,
            page_content=self.text,
            metadata=self.to_vector_metadata(),
        )


# ---------- Link (stored in the link table, not in the vector store) ----------

class Link(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_chunk_id: str
    target_chunk_id: str
    link_type: LinkType
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = ""   # why linked: matched identifier, comment excerpt, similarity score

    @model_validator(mode="after")
    def _no_self_link(self) -> Link:
        if self.source_chunk_id == self.target_chunk_id:
            raise ValueError("a chunk cannot link to itself")
        return self