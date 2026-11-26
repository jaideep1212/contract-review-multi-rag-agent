import pytest
from contract_review.common.models import (
    Chunk, ClassificationMethod, DocType, ElementType, Section, make_doc_id,
)

BASE = dict(
    source_file="drafts/contract_001.pdf", doc_type=DocType.CONTRACT_DRAFT,
    section=Section.SERVICE, classification_method=ClassificationMethod.HEADING_RULE,
    classification_confidence=1.0, element_type=ElementType.TEXT, run_id="test",
)

def test_ids_are_deterministic():
    doc_id = make_doc_id("drafts/contract_001.pdf")
    a = Chunk.create("Availability shall be 97%.", doc_id=doc_id, chunk_index=0, **BASE)
    b = Chunk.create("Availability shall be 97%.", doc_id=doc_id, chunk_index=0, **BASE)
    assert a.metadata.chunk_id == b.metadata.chunk_id

def test_vector_metadata_is_flat():
    c = Chunk.create("x", doc_id="d1", chunk_index=0, heading_path=["Service", "SLA"], **BASE)
    meta = c.to_vector_metadata()
    assert meta["section"] == "service"
    assert meta["heading_path"] == "Service > SLA"
    assert "clause_id" not in meta   # None values removed

def test_default_general_must_be_general():
    with pytest.raises(ValueError):
        Chunk.create("x", doc_id="d1", chunk_index=0,
                     **{**BASE, "classification_method": ClassificationMethod.DEFAULT_GENERAL})