"""pipeline/draft_store.py: the reviewed drafts' vectors in a second Qdrant folder."""
import pytest

from contract_review.pipeline.draft_store import (
    DraftPart,
    DraftStore,
    DraftStoreConfig,
    ReviewInfo,
    StoreError,
    new_review_id,
    parts_from_report,
)

MODEL = "test-model"


def info(review_id="contract_draft_20261212-101500", created="2026-12-12T10:15:00",
         model=MODEL):
    return ReviewInfo(review_id=review_id, draft_file="contract_draft.pdf",
                      draft_sha256="ab" * 32, report_file="contract_draft_report_x.xlsx",
                      created=created, embedding_model=model, dimension=3)


def part(i, vector=(1.0, 0.0, 0.0), section="service"):
    return DraftPart(part_id=f"P{i}", chunk_id=f"c{i}", clause="Clause 4.2 - Service levels",
                     clause_key="4 Service > 4.2 Service levels", section=section,
                     headings=["4 Service", "4.2 Service levels"], element_type="table_row",
                     text=f"Severity: P{i}", layout={"kind": "table_row", "table": "d:1",
                                                     "header": ["Severity"], "cells": [f"P{i}"]},
                     vector=list(vector), position=i)


@pytest.fixture
def config(tmp_path):
    return DraftStoreConfig(path=tmp_path / "drafts")


@pytest.fixture
def store(config):
    s = DraftStore(config, model_name=MODEL, dimension=3)
    yield s
    s.close()


def test_save_and_load_one_review_in_order(store):
    assert store.save_review(info(), [part(10), part(2), part(1)]) == 3
    got, parts = store.load_review(info().review_id)
    assert got == info().__class__(**{**info().__dict__, "parts": 3})
    assert [p.part_id for p in parts] == ["P1", "P2", "P10"]           # draft order
    assert parts[0].layout["cells"] == ["P1"] and parts[0].vector == [1.0, 0.0, 0.0]
    assert parts[0].headings == ["4 Service", "4.2 Service levels"]


def test_saving_again_replaces_the_review(store):
    store.save_review(info(), [part(1), part(2)])
    store.save_review(info(), [part(3)])
    assert [p.part_id for p in store.load_review(info().review_id)[1]] == ["P3"]


def test_reviews_are_kept_apart_newest_first_and_deleted_one_by_one(store):
    store.save_review(info("a_1", "2026-12-01T09:00:00"), [part(1)])
    store.save_review(info("b_2", "2026-12-12T09:00:00"), [part(1), part(2)])
    assert [r.review_id for r in store.reviews()] == ["b_2", "a_1"]
    assert store.delete_review("a_1") == 1 and store.delete_review("a_1") == 0
    assert [r.review_id for r in store.reviews()] == ["b_2"]
    with pytest.raises(StoreError, match="no review 'a_1'"):
        store.load_review("a_1")


def test_wrong_vector_size_and_wrong_model_are_refused(store, config):
    with pytest.raises(StoreError, match="3 dimensions"):
        store.save_review(info(), [part(1, vector=(1.0, 0.0))])
    with pytest.raises(StoreError, match="embedded with other-model"):
        store.save_review(info(model="other-model"), [part(1)])
    store.save_review(info(), [part(1)])
    store.close()
    with DraftStore(config, model_name="other-model", dimension=3) as other:
        with pytest.raises(StoreError, match="set EMBED_MODEL back"):
            other.load_review(info().review_id)
    with pytest.raises(StoreError, match="3-dimensional"):
        DraftStore(config, model_name=MODEL, dimension=4)


def test_settings_from_env(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(os, "environ", dict(os.environ))     # load_dotenv writes into it
    for var in ("DRAFT_STORE_PATH", "DRAFT_COLLECTION", "DRAFT_STORE_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / "t.env"
    env.write_text(f"DRAFT_STORE_PATH={tmp_path / 'd'}\nDRAFT_COLLECTION=x\n"
                   "DRAFT_STORE_ENABLED=false\n")
    c = DraftStoreConfig.from_env(env)
    assert (c.path, c.collection, c.enabled) == (tmp_path / "d", "x", False)


def test_parts_from_the_review_report():
    doc = {"sheets": [
        {"rows": [{"id": "P2", "chunk_id": "c2", "position": 7, "clause": "Clause 2.1 - Def",
                   "headings": ["2 Legal", "2.1 Def"], "part": "table_row",
                   "draft_text": "Schedule: 1", "layout": {"cells": ["1"]},
                   "filed_under": {"section": "legal"}}]},
        {"rows": [{"id": "P1", "chunk_id": "c1", "position": 3, "clause": "Title",
                   "headings": [],
                   "part": "text", "draft_text": "Supply Agreement",
                   "filed_under": {"section": "general"}},
                  {"id": "P3", "chunk_id": "no-vector", "clause": "x", "headings": [],
                   "draft_text": "x", "filed_under": {"section": "general"}}]}]}
    parts = parts_from_report(doc, {"c1": [0.1], "c2": [0.2]})
    assert [(p.part_id, p.section, p.clause_key, p.position) for p in parts] == [
        ("P1", "general", "#c1", 3), ("P2", "legal", "2 Legal > 2.1 Def", 7)]
    assert parts[1].layout == {"cells": ["1"]}


def test_fixed_template_parts_are_kept_as_f_parts_in_document_order():
    from contract_review.common.models import (
        DocType,
        ElementType,
        ParsedDocument,
        ParsedElement,
        SourceInfo,
        TableData,
    )
    from contract_review.pipeline.chunk import chunk as cut
    table = TableData(header=["Schedule", "Document"], rows=[["1", "Product description"]])
    els = [ParsedElement(text="This Agreement sets the framework.", order=0, clause_id="1",
                         element_type=ElementType.TEXT, heading_path=["1 Front Matter"]),
           ParsedElement(text=table.to_markdown(), order=1, clause_id="6.1", table=table,
                         element_type=ElementType.TABLE,
                         heading_path=["6 Schedules", "6.1 Schedules"])]
    doc = ParsedDocument(doc_id="d", source_file="d.pdf", parser="fake", elements=els,
                         source=SourceInfo(doc_type=DocType.CONTRACT_DRAFT))
    fixed = [c for c in cut(doc, run_id="r") if c.metadata.element_type.value != "table"]
    vectors = {c.metadata.chunk_id: [0.5] for c in fixed} | {"c9": [0.1]}
    report = {"sheets": [{"rows": [{"id": "P1", "chunk_id": "c9", "position": 1,
                                    "clause": "Clause 2.1", "headings": ["2 Legal"],
                                    "draft_text": "x", "filed_under": {"section": "legal"}}]}]}
    parts = parts_from_report(report, vectors, fixed=fixed)
    assert [p.part_id for p in parts] == ["F1", "P1", "F2"]       # draft order
    f1, f2 = parts[0], parts[2]
    assert f1.fixed and f1.section == "fixed" and f1.clause == "Clause 1 - Front Matter"
    assert f2.layout["cells"] == ["1", "Product description"]
    assert f2.text == "Schedule: 1; Document: Product description"


def test_review_id_is_draft_name_and_time():
    from datetime import datetime
    assert new_review_id("x/contract_draft.pdf", datetime(2026, 12, 12, 10, 15)) == \
        "contract_draft_20261212-101500"
