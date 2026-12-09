import pytest

from contract_review.common.models import (
    Chunk,
    ClassificationMethod,
    DocType,
    ElementType,
    ImageInfo,
    ParsedElement,
    Section,
    SourceInfo,
    TableData,
    make_content_id,
    make_doc_id,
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

# ---------- Parsing models (schema 1.1) ----------

def test_content_id_depends_only_on_bytes():
    assert make_content_id(b"draft v1") == make_content_id(b"draft v1")
    assert make_content_id(b"draft v1") != make_content_id(b"draft v2")


def test_source_info_previous_version_needs_version():
    with pytest.raises(ValueError):
        SourceInfo(doc_type=DocType.PREVIOUS_VERSION)
    assert SourceInfo(doc_type=DocType.PREVIOUS_VERSION, version=2).version == 2


def test_source_info_is_frozen():
    info = SourceInfo(doc_type=DocType.SIGNED_CONTRACT, section_hint=Section.SERVICE)
    with pytest.raises(ValueError):
        info.contract_id = "C-1"


SLA = TableData(
    header=["Severity", "Initial response", "Notes"],
    rows=[["P1 Critical", "1 hour", ""], ["P2 High", "4 business hours", "Workaround"]],
    caption="Response targets",
)


def test_row_text_pairs_values_with_headers_and_skips_empty_cells():
    assert SLA.row_text(0) == "Severity: P1 Critical; Initial response: 1 hour"
    assert SLA.row_text(1) == ("Severity: P2 High; Initial response: 4 business hours; "
                               "Notes: Workaround")


def test_key_value_row_text():
    t = TableData(header=["Field", "Value"], rows=[["TERM", "36 months"], ["", "renewable"]],
                  key_value=True)
    assert t.row_text(0) == "TERM: 36 months"
    assert t.row_text(1) == "renewable"


def test_table_rejects_ragged_rows():
    with pytest.raises(ValueError):
        TableData(header=["A", "B"], rows=[["1", "2"], ["3"]])


def test_table_markdown():
    assert SLA.to_markdown().splitlines()[:3] == [
        "| Severity | Initial response | Notes |", "|---|---|---|", "| P1 Critical | 1 hour |  |"]


def test_image_as_text_order_and_labels():
    info = ImageInfo(source="vector", caption="Figure 1 - Flow",
                     labels=["Forecast", "Build"], ocr_text="extra")
    assert info.as_text() == ("Figure 1 - Flow\nDiagram labels: Forecast | Build\n"
                              "Text in image: extra")
    assert ImageInfo(source="raster").as_text() == ""


def test_element_payload_must_match_type():
    with pytest.raises(ValueError):                      # TABLE without its grid
        ParsedElement(text="x", element_type=ElementType.TABLE, order=0)
    with pytest.raises(ValueError):                      # grid on a TEXT element
        ParsedElement(text="x", element_type=ElementType.TEXT, order=0, table=SLA)
    with pytest.raises(ValueError):                      # IMAGE without image info
        ParsedElement(text="x", element_type=ElementType.IMAGE, order=0)
    ok = ParsedElement(text=SLA.to_markdown(), element_type=ElementType.TABLE, order=0, table=SLA)
    assert ok.table.caption == "Response targets"


def test_schema_version_bumped():
    from contract_review.common.models import SCHEMA_VERSION
    assert SCHEMA_VERSION == "1.2"
