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

SCHEMA_VERSION = "1.2"   # 1.1: TABLE_ROW and IMAGE element types; 1.2: table cells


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
    SEMANTIC_SIMILARITY = "semantic_similarity"  # draft clause: votes of similar KB passages
    DEFAULT_GENERAL = "default_general"      # nothing matched -> general


class ElementType(str, Enum):
    TEXT = "text"
    LIST = "list"
    TABLE = "table"           # whole table (parse output; also kept as a display chunk)
    TABLE_ROW = "table_row"   # one row rewritten as "Header: value; ..." (retrieval chunk)
    IMAGE = "image"           # picture or diagram: caption + labels + OCR text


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


def make_content_id(data: bytes) -> str:
    """Doc ID from the file bytes. Used for drafts, which live in memory only:
    the same file uploaded twice gets the same ID, so it doubles as the cache key."""
    return hashlib.sha256(data).hexdigest()[:16]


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

    # Tables: the original layout, so a table row can be written back as a table row
    table_key: str | None = None             # same value for every row of one table
    table_header: list[str] | None = None    # None for a "Field | Value" table (no header)
    table_cells: list[str] | None = None     # this row's cells, in header order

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

# ---------- Parsing output (parse.py -> chunk.py), never stored ----------

class SourceInfo(BaseModel):
    """What we know about a file before reading it (from the manifest, or the caller for drafts)."""
    model_config = ConfigDict(frozen=True)

    doc_type: DocType
    contract_id: str | None = None
    version: int | None = Field(default=None, ge=1)
    section_hint: Section | None = None   # from the knowledge-base folder (legal/, service/, ...)

    @model_validator(mode="after")
    def _check_version(self) -> SourceInfo:
        if self.doc_type == DocType.PREVIOUS_VERSION and self.version is None:
            raise ValueError("previous_version documents must have a version number")
        return self


class TableData(BaseModel):
    """A table as a grid, so it can be split into rows without losing the header meaning."""
    model_config = ConfigDict(frozen=True)

    header: list[str] = Field(min_length=1)
    rows: list[list[str]] = Field(min_length=1)
    caption: str | None = None
    key_value: bool = False     # 2-column "Field | Value" table without a real header row

    @model_validator(mode="after")
    def _check_shape(self) -> TableData:
        if any(len(r) != len(self.header) for r in self.rows):
            raise ValueError("every row must have as many cells as the header")
        return self

    def row_text(self, i: int) -> str:
        """One row as a sentence: 'Severity: P1 Critical; Initial response: 1 hour'."""
        row = self.rows[i]
        if self.key_value:
            return f"{row[0]}: {row[1]}" if row[0] else row[1]
        return "; ".join(f"{h}: {v}" for h, v in zip(self.header, row, strict=True) if v)

    def to_markdown(self) -> str:
        lines = ["| " + " | ".join(self.header) + " |", "|" + "---|" * len(self.header)]
        lines += ["| " + " | ".join(r) + " |" for r in self.rows]
        return "\n".join(lines)


class ImageInfo(BaseModel):
    """What we could read from a picture or diagram. ParsedElement.text is built from this."""
    model_config = ConfigDict(frozen=True)

    source: str                       # "raster" (embedded picture), "vector" (drawn diagram),
                                      # "scanned_page", "image_file"
    caption: str | None = None
    labels: list[str] = Field(default_factory=list)   # diagram box labels, in reading order
    ocr_text: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=100.0)
    description: str | None = None    # from an optional vision model (image_describer)
    asset_path: str | None = None     # saved crop for display; None for in-memory drafts

    def as_text(self) -> str:
        parts = []
        if self.caption:
            parts.append(self.caption)
        if self.labels:
            parts.append("Diagram labels: " + " | ".join(self.labels))
        if self.description:
            parts.append("Description: " + self.description)
        if self.ocr_text:
            parts.append("Text in image: " + self.ocr_text)
        return "\n".join(parts)


class ParsedElement(BaseModel):
    """One clean content block (paragraph, list, table or image) in reading order.

    Headings are not elements; they live in heading_path of the elements under them.
    """
    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)   # tables: markdown; images: ImageInfo.as_text()
    element_type: ElementType
    page_number: int | None = None
    heading_path: list[str] = Field(default_factory=list)  # ["4 Service Terms", "4.2 Service ..."]
    clause_id: str | None = None   # number of the nearest numbered heading, e.g. "4.2"
    order: int = Field(ge=0)       # position in the document
    table: TableData | None = None
    image: ImageInfo | None = None

    @model_validator(mode="after")
    def _check_payload(self) -> ParsedElement:
        if (self.element_type == ElementType.TABLE) != (self.table is not None):
            raise ValueError("table data is required for TABLE elements and only for them")
        if (self.element_type == ElementType.IMAGE) != (self.image is not None):
            raise ValueError("image info is required for IMAGE elements and only for them")
        return self


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source_file: str               # relative to the knowledge-base root, forward slashes
    source: SourceInfo
    parser: str                    # which backend produced it ("pdfplumber", "unstructured")
    page_count: int | None = None
    elements: list[ParsedElement]
    warnings: list[str] = Field(default_factory=list)  # e.g. "no numbered headings found"
