"""parse.py: the entry point of piece 1.

Part 1 replaces unstructured with a stand-in returning fixed elements: IDs, image folders,
heading context and errors are checked exactly, without unstructured installed.
Part 2 parses the sample contract end to end with unstructured.
"""
import os
import shutil
from pathlib import Path

import pytest

from contract_review.common.models import DocType, ElementType, SourceInfo
from contract_review.pipeline import parse as parse_module
from contract_review.pipeline.parse import ParseConfig, ParseError, parse
from contract_review.pipeline.parsers.backend import PartitionConfig, PartitionError, RawElement

DRAFT = SourceInfo(doc_type=DocType.CONTRACT_DRAFT)
SIGNED = SourceInfo(doc_type=DocType.SIGNED_CONTRACT, contract_id="C-001")

CONTRACT = [
    RawElement("Title", "Framework Agreement", page=1),               # cover
    RawElement("Title", "Table of Contents", page=2),
    RawElement("NarrativeText", "1 Front Matter ... 3", page=2),
    RawElement("ListItem", "1. Front Matter", page=3),
    RawElement("NarrativeText", "This Agreement establishes the framework.", page=3),
    RawElement("ListItem", "2. Legal Terms", page=3),
    RawElement("Title", "2.1 Definitions", page=3),
    RawElement("NarrativeText", "Affiliate means any entity under common control.", page=3),
    RawElement("Title", "2.2 Confidentiality", page=4),
    RawElement("Table", "Severity P1", page=4,
               table_html="<table><tr><td>Severity</td><td>Response</td></tr>"
                          "<tr><td>P1</td><td>1 hour</td></tr></table>"),
]


@pytest.fixture
def stand_in(monkeypatch):
    """Replace unstructured: returns `elements`, records how it was called."""
    calls = []

    def install(elements=CONTRACT):
        def fake(path, config, *, image_dir=None):
            calls.append({"path": path, "config": config, "image_dir": image_dir})
            return list(elements)
        monkeypatch.setattr(parse_module, "partition_file", fake)
        return calls
    return install


@pytest.fixture
def a_file(tmp_path) -> Path:
    f = tmp_path / "kb" / "legal" / "signed_001.pdf"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"%PDF-1.4 contract bytes")
    return f


# ======================= Part 1: with a stand-in for unstructured =======================

def test_heading_context_on_every_element(stand_in, a_file):
    stand_in()
    doc = parse(a_file, DRAFT)
    assert [(e.text[:20], e.clause_id, e.heading_path) for e in doc.elements] == [
        ("This Agreement estab", "1", ["1 Front Matter"]),
        ("Affiliate means any ", "2.1", ["2 Legal Terms", "2.1 Definitions"]),
        ("| Severity | Respons", "2.2", ["2 Legal Terms", "2.2 Confidentiality"]),
    ]
    assert [e.order for e in doc.elements] == [0, 1, 2]


def test_cover_and_contents_skipped(stand_in, a_file):
    stand_in()
    text = " ".join(e.text for e in parse(a_file, DRAFT).elements)
    assert "Framework Agreement" not in text and "Front Matter ... 3" not in text


def test_front_matter_kept_when_switched_off(stand_in, a_file):
    stand_in()
    doc = parse(a_file, DRAFT, config=ParseConfig(skip_front_matter=False))
    assert doc.elements[0].text == "Framework Agreement"


def test_tables_keep_their_grid(stand_in, a_file):
    stand_in()
    table = next(e for e in parse(a_file, DRAFT).elements if e.element_type == ElementType.TABLE)
    assert table.table.row_text(0) == "Severity: P1; Response: 1 hour"


def test_document_fields(stand_in, a_file):
    stand_in()
    doc = parse(a_file, SIGNED, root=a_file.parents[1])
    assert doc.source_file == "legal/signed_001.pdf"
    assert doc.source == SIGNED and doc.parser == "unstructured" and doc.page_count == 4
    assert doc.warnings == []


def test_unnumbered_document_keeps_everything_and_warns(stand_in, a_file):
    stand_in([RawElement("Title", "Torque specifications", page=1, depth=0),
              RawElement("NarrativeText", "M20 bolts: 400 Nm.", page=1)])
    doc = parse(a_file, SourceInfo(doc_type=DocType.TECHNICAL_DOC))
    assert [(e.text, e.heading_path, e.clause_id) for e in doc.elements] == [
        ("M20 bolts: 400 Nm.", ["Torque specifications"], None)]
    assert "no numbered headings found" in doc.warnings[0]


def test_empty_result_warns(stand_in, a_file):
    stand_in([])
    doc = parse(a_file, DRAFT)
    assert doc.elements == [] and "no content extracted" in doc.warnings


# ---------- IDs: knowledge base by path, drafts by content ----------

def test_draft_id_comes_from_bytes(stand_in, a_file, tmp_path):
    stand_in()
    copy = tmp_path / "renamed.pdf"
    shutil.copy(a_file, copy)
    assert parse(copy, DRAFT).doc_id == parse(a_file, DRAFT).doc_id      # same bytes
    a_file.write_bytes(b"%PDF-1.4 one byte changed!")
    assert parse(a_file, DRAFT).doc_id != parse(copy, DRAFT).doc_id


def test_knowledge_base_id_comes_from_path(stand_in, a_file):
    stand_in()
    root = a_file.parents[1]
    first = parse(a_file, SIGNED, root=root).doc_id
    a_file.write_bytes(b"%PDF-1.4 new version of the same file")
    assert parse(a_file, SIGNED, root=root).doc_id == first   # same path: update, not duplicate


# ---------- Images: saved for the knowledge base only ----------

def test_knowledge_base_crops_saved_per_document(stand_in, a_file, tmp_path):
    calls = stand_in()
    doc = parse(a_file, SIGNED, root=a_file.parents[1],
                config=ParseConfig(asset_dir=tmp_path / "assets"))
    assert calls[0]["image_dir"] == tmp_path / "assets" / doc.doc_id


def test_drafts_never_save_images_even_with_asset_dir(stand_in, a_file, tmp_path):
    calls = stand_in()
    parse(a_file, DRAFT, config=ParseConfig(asset_dir=tmp_path / "assets"))
    assert calls[0]["image_dir"] is None


def test_partition_settings_are_passed_on(stand_in, a_file):
    calls = stand_in()
    cfg = ParseConfig(partition=PartitionConfig(languages=("eng", "deu")))
    parse(a_file, DRAFT, config=cfg)
    assert calls[0]["config"].languages == ("eng", "deu")


# ---------- Errors ----------

def test_missing_file(tmp_path):
    with pytest.raises(ParseError, match="not found"):
        parse(tmp_path / "nope.pdf", DRAFT)


def test_partition_errors_become_parse_errors(monkeypatch, a_file):
    def broken(path, config, *, image_dir=None):
        raise PartitionError("signed_001.pdf: Poppler is not installed or not on PATH")
    monkeypatch.setattr(parse_module, "partition_file", broken)
    with pytest.raises(ParseError, match="Poppler"):
        parse(a_file, DRAFT)


# ======================= Part 2: the sample contract, end to end =======================

def _unstructured():
    pytest.importorskip("unstructured")


def test_contract_end_to_end_fast(contract_draft_pdf):
    _unstructured()
    doc = parse(contract_draft_pdf, DRAFT, config=ParseConfig(
        partition=PartitionConfig(strategy="fast")))
    assert doc.page_count == 10
    assert {e.clause_id for e in doc.elements} >= {
        "1", "2.1", "2.2", "2.3", "3.1", "3.2", "3.3", "4.1", "4.2", "5.1", "5.2",
        "6.1", "6.2", "6.3"}
    first = doc.elements[0]
    assert first.clause_id == "1" and first.text.startswith("This Agreement establishes")
    sla = next(e for e in doc.elements if e.clause_id == "4.2")
    assert sla.heading_path == ["4 Service Terms", "4.2 Service Levels; Reporting; Remedies"]
    assert any("not extracted as grids" in w for w in doc.warnings)      # fast mode


@pytest.mark.skipif(not os.environ.get("RUN_HIRES"), reason="slow: set RUN_HIRES=1 to run")
def test_contract_end_to_end_hi_res(contract_draft_pdf):
    _unstructured()
    doc = parse(contract_draft_pdf, DRAFT)
    tables = [e for e in doc.elements if e.element_type == ElementType.TABLE]
    assert {t.clause_id for t in tables} >= {"3.3", "4.2", "5.2", "6.1"}
    sla = next(t.table for t in tables if t.clause_id == "4.2")
    assert sla.header[0] == "Severity" and len(sla.rows) == 4
