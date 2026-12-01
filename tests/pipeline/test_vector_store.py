"""vector_store.py: Qdrant local mode in a temporary folder (real database, no server).

Vectors are tiny hand-made 4-dimensional ones, so which chunk should win a search is obvious.
"""
import os
from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")

from contract_review.common.models import Chunk as ChunkModel  # noqa: E402
from contract_review.common.models import (  # noqa: E402
    ClassificationMethod,
    DocType,
    ElementType,
    Section,
)
from contract_review.pipeline.embed import EmbeddedChunk  # noqa: E402
from contract_review.pipeline.vector_store import (  # noqa: E402
    ENV_NAMES,
    StoreError,
    VectorStore,
    VectorStoreConfig,
    read_chunks,
)

MODEL = "BAAI/bge-small-en-v1.5"
SERVICE_PATH = ["4 Service Terms", "4.2 Service Levels; Reporting; Remedies"]


def unit(*xs):
    n = sum(x * x for x in xs) ** 0.5
    return [x / n for x in xs]


def embedded(text, vector, *, doc_id="doc1", index=0, section=Section.SERVICE,
             doc_type=DocType.SIGNED_CONTRACT, contract_id="C-001", version=None,
             path=SERVICE_PATH):
    chunk = ChunkModel.create(
        text, doc_id=doc_id, chunk_index=index, source_file=f"{doc_id}.pdf", doc_type=doc_type,
        contract_id=contract_id, version=version, section=section,
        classification_method=ClassificationMethod.DOCUMENT_MAPPING,
        classification_confidence=1.0, clause_id="4.2", parent_clause_id="4",
        heading_path=path, element_type=ElementType.TEXT, page_number=8, run_id="run1")
    return EmbeddedChunk(chunk, vector, text)


@pytest.fixture
def config(tmp_path):
    return VectorStoreConfig(path=tmp_path / "qdrant", collection="kb_test")


@pytest.fixture
def store(config):
    s = VectorStore(config, model_name=MODEL, dimension=4)
    yield s
    s.close()


P1_ONE_HOUR = embedded("P1 incidents are answered within one hour.", unit(1, 0, 0, 0))
P2_FOUR_HOURS = embedded("P2 incidents are answered within four hours.", unit(1, 1, 0, 0),
                         index=1)
PACKAGING = embedded("Packaging shall be free of PVC.", unit(0, 0, 1, 0), doc_id="doc2",
                     section=Section.SUSTAINABILITY, contract_id="C-002",
                     path=["5 Sustainability Terms"])


# ---------- Store and search ----------

def test_store_and_count(store):
    assert store.replace_documents([P1_ONE_HOUR, P2_FOUR_HOURS, PACKAGING]) == 3
    assert store.count() == 3 and store.count("doc1") == 2


def test_most_similar_first(store):
    store.replace_documents([P1_ONE_HOUR, P2_FOUR_HOURS, PACKAGING])
    hits = store.search(unit(1, 0.1, 0, 0), k=3)
    assert [h.chunk.text for h in hits][:2] == [P1_ONE_HOUR.chunk.text, P2_FOUR_HOURS.chunk.text]
    assert hits[0].score > hits[1].score > hits[2].score
    assert hits[0].score == pytest.approx(0.995, abs=0.01)


def test_hit_is_the_full_chunk(store):
    store.replace_documents([P1_ONE_HOUR])
    (hit,) = store.search(unit(1, 0, 0, 0), k=1)
    original = P1_ONE_HOUR.chunk
    assert hit.chunk.text == original.text
    m = hit.chunk.metadata
    assert m.heading_path == SERVICE_PATH                       # list again, not a string
    assert (m.section, m.doc_type, m.clause_id, m.parent_clause_id, m.page_number) == (
        Section.SERVICE, DocType.SIGNED_CONTRACT, "4.2", "4", 8)
    assert m.chunk_id == original.metadata.chunk_id


# ---------- Filters ----------

def test_filter_by_section(store):
    store.replace_documents([P1_ONE_HOUR, PACKAGING])
    hits = store.search(unit(1, 0, 1, 0), k=5, sections=[Section.SUSTAINABILITY])
    assert [h.chunk.metadata.section for h in hits] == [Section.SUSTAINABILITY]


def test_filter_by_document_type(store):
    prev = embedded("P1 within two hours (v2).", unit(1, 0, 0, 0.1), doc_id="doc3",
                    doc_type=DocType.PREVIOUS_VERSION, version=2)
    store.replace_documents([P1_ONE_HOUR, prev])
    hits = store.search(unit(1, 0, 0, 0), k=5, doc_types=[DocType.PREVIOUS_VERSION])
    assert [h.chunk.metadata.doc_id for h in hits] == ["doc3"]


def test_exclude_a_contract(store):
    store.replace_documents([P1_ONE_HOUR, PACKAGING])
    hits = store.search(unit(1, 0, 1, 0), k=5, exclude_contract_id="C-001")
    assert {h.chunk.metadata.contract_id for h in hits} == {"C-002"}


def test_minimum_score(store):
    store.replace_documents([P1_ONE_HOUR, PACKAGING])
    hits = store.search(unit(1, 0, 0, 0), k=5, min_score=0.5)
    assert [h.chunk.text for h in hits] == [P1_ONE_HOUR.chunk.text]


# ---------- Re-ingestion replaces ----------

def test_reingestion_removes_old_chunks_of_that_document_only(store):
    store.replace_documents([P1_ONE_HOUR, P2_FOUR_HOURS, PACKAGING])
    # doc1 edited: a paragraph inserted at the start, so every chunk id changed
    new = [embedded("New opening paragraph of the service clause.", unit(0, 0, 0, 1), index=0),
           embedded(P1_ONE_HOUR.chunk.text, unit(1, 0, 0, 0), index=1)]
    store.replace_documents(new)
    assert store.count("doc1") == 2 and store.count("doc2") == 1
    texts = {h.chunk.text for h in store.search(unit(1, 1, 1, 1), k=10)}
    assert P2_FOUR_HOURS.chunk.text not in texts                 # old chunk gone


def test_delete_document(store):
    store.replace_documents([P1_ONE_HOUR, PACKAGING])
    store.delete_document("doc1")
    assert store.count() == 1


# ---------- Refusals ----------

def test_drafts_are_never_stored(store):
    draft = embedded("Draft clause.", unit(1, 0, 0, 0), doc_id="draft1",
                     doc_type=DocType.CONTRACT_DRAFT)
    with pytest.raises(StoreError, match="draft chunks are never stored"):
        store.replace_documents([P1_ONE_HOUR, draft])
    assert store.count() == 0                                     # nothing written


def test_wrong_vector_size_refused(store):
    with pytest.raises(StoreError, match="wrong size"):
        store.replace_documents([embedded("x y z", [1.0, 0.0])])
    with pytest.raises(StoreError, match="size 2"):
        store.search([1.0, 0.0])


def test_empty_input_is_fine(store):
    assert store.replace_documents([]) == 0


# ---------- One model per collection ----------

def test_data_survives_reopening(config):
    with VectorStore(config, model_name=MODEL, dimension=4) as s:
        s.replace_documents([P1_ONE_HOUR])
    with VectorStore(config, model_name=MODEL, dimension=4) as s:
        assert s.count() == 1


def test_other_model_is_refused(config):
    with VectorStore(config, model_name=MODEL, dimension=4) as s:
        s.replace_documents([P1_ONE_HOUR])
    with pytest.raises(StoreError, match="was built with BAAI/bge-small-en-v1.5"):
        VectorStore(config, model_name="BAAI/bge-base-en-v1.5", dimension=4)


def test_other_vector_size_is_refused(config):
    VectorStore(config, model_name=MODEL, dimension=4).close()
    with pytest.raises(StoreError, match="4-dimensional"):
        VectorStore(config, model_name=MODEL, dimension=384)


def test_open_from_embedder(config):
    class FakeEmbedder:
        model_name, dimension = MODEL, 4
    with VectorStore.for_embedder(config, FakeEmbedder()) as s:
        assert (s.model_name, s.dimension) == (MODEL, 4)


def test_second_process_on_same_folder_is_explained(config, store):
    with pytest.raises(StoreError, match="in use by another program"):
        VectorStore(config, model_name=MODEL, dimension=4)


# ---------- Settings from .env ----------

@pytest.fixture
def env(monkeypatch, tmp_path):
    for var in ENV_NAMES.values():
        monkeypatch.delenv(var, raising=False)
    yield tmp_path / ".env"
    for var in ENV_NAMES.values():
        os.environ.pop(var, None)


def test_from_env_defaults(env):
    assert VectorStoreConfig.from_env(env) == VectorStoreConfig()


def test_from_env_reads_the_file(env):
    env.write_text("VECTOR_STORE_PATH=data/qdrant\nVECTOR_COLLECTION=kb_v2\n")
    cfg = VectorStoreConfig.from_env(env)
    assert (cfg.path, cfg.collection, cfg.url) == (Path("data/qdrant"), "kb_v2", None)


def test_project_env_is_valid(env, monkeypatch):
    """The project's own .env loads without errors (its values may differ from the defaults)."""
    import os
    from pathlib import Path
    project_env = Path(__file__).resolve().parents[2] / ".env"
    if not project_env.is_file():
        pytest.skip("no .env in the project root")
    monkeypatch.setattr(os, "environ", dict(os.environ))   # values from .env stay in this test
    VectorStoreConfig.from_env(project_env)


# ---------- Pieces 2-4 together ----------

def test_chunk_embed_store_search(config):
    from contract_review.common.models import ParsedDocument, ParsedElement, SourceInfo
    from contract_review.pipeline.chunk import chunk
    from contract_review.pipeline.embed import EmbedConfig, Embedder

    class FakeModel:                       # 4-dim vectors from word counts, deterministic
        max_seq_length, tokenizer = 512, None

        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, **kw):
            import numpy as np
            out = []
            for t in texts:
                v = np.array([t.count("P1") + 1, t.count("hour") + 1, len(t) % 7 + 1, 1.0])
                out.append(v / np.linalg.norm(v))
            return np.array(out)

    def doc(doc_id, doc_type, text):
        return ParsedDocument(
            doc_id=doc_id, source_file=f"{doc_id}.pdf", parser="unstructured",
            source=SourceInfo(doc_type=doc_type, contract_id=doc_id),
            elements=[ParsedElement(text=text, element_type=ElementType.TEXT, clause_id="4.2",
                                    heading_path=SERVICE_PATH, order=0)])

    embedder = Embedder(EmbedConfig(), model=FakeModel())
    kb_text = "The Supplier shall respond to P1 incidents within one hour."
    kb = embedder.embed_chunks(chunk(doc("signed1", DocType.SIGNED_CONTRACT, kb_text),
                                     run_id="r"), persist=True)
    with VectorStore.for_embedder(config, embedder) as store:
        store.replace_documents(kb)
        draft = embedder.embed_chunks(chunk(doc("draft1", DocType.CONTRACT_DRAFT, kb_text),
                                            run_id="r"))
        (hit,) = store.search(draft[0].vector, k=1, sections=[Section.SERVICE])
        assert hit.chunk.text == kb_text and hit.score == pytest.approx(1.0, abs=1e-5)


# ---------- Reading back what was stored ----------

def test_read_chunks_in_document_order_and_by_section(config):
    with VectorStore(config, model_name=MODEL, dimension=4) as s:
        s.replace_documents([
            embedded("b second", unit(1, 0, 0, 0), doc_id="b", index=1),
            embedded("b first", unit(0, 1, 0, 0), doc_id="b", index=0),
            embedded("a general", unit(0, 0, 1, 0), doc_id="a", section=Section.GENERAL),
        ])
    assert [c.text for c in read_chunks(config)] == ["a general", "b first", "b second"]
    general = read_chunks(config, section=Section.GENERAL)
    assert [c.text for c in general] == ["a general"]
    assert general[0].metadata.heading_path == SERVICE_PATH


def test_read_chunks_many_pages(config):
    with VectorStore(config, model_name=MODEL, dimension=4) as s:
        s.replace_documents([embedded(f"t{i}", unit(1, i, 0, 0), index=i) for i in range(30)])
    assert len(read_chunks(config, batch=7)) == 30


def test_read_chunks_never_creates_a_store(tmp_path):
    missing = VectorStoreConfig(path=tmp_path / "nothing", collection="kb")
    with pytest.raises(StoreError, match="run the ingestion first"):
        read_chunks(missing)
    assert not (tmp_path / "nothing").exists()


def test_read_chunks_missing_collection(config, store):
    store.close()
    other = VectorStoreConfig(path=config.path, collection="other")
    with pytest.raises(StoreError, match="collection 'other' does not exist"):
        read_chunks(other)
