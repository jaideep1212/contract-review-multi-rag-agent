"""retrieve.py: a draft, clause by clause, against a small knowledge base.

Real Qdrant (local mode, temporary folder) and a fake "bag of words" embedding model: texts
that share words get similar vectors, so which clause should win is predictable - offline,
no model download. The last test reviews the sample contract end to end.
"""
import os
import re
import zlib
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")   # installed with sentence-transformers / qdrant-client
pytest.importorskip("qdrant_client")

from contract_review.agents.master_agent import MasterAgent as Retriever  # noqa: E402
from contract_review.common.models import (  # noqa: E402
    DocType,
    ElementType,
    ParsedDocument,
    ParsedElement,
    Section,
    SourceInfo,
    TableData,
)
from contract_review.pipeline.chunk import chunk  # noqa: E402
from contract_review.pipeline.embed import EmbedConfig, Embedder  # noqa: E402
from contract_review.pipeline.retrieve import ENV_NAMES, RetrieveConfig  # noqa: E402
from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig  # noqa: E402

DIM = 64


class BagOfWords:
    """Fake embedding model: each word lands in one of 64 slots; shared words = similar."""
    max_seq_length, tokenizer = 512, None

    def __init__(self):
        self.calls = 0

    def get_sentence_embedding_dimension(self):
        return DIM

    def encode(self, texts, **kw):
        self.calls += 1
        out = []
        for t in texts:
            v = np.zeros(DIM)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[zlib.crc32(w.encode()) % DIM] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)


LEGAL = ["2 Legal Terms", "2.3 Liability"]
SERVICE = ["4 Service Terms", "4.2 Service Levels"]
GREEN = ["5 Sustainability Terms", "5.2 Packaging"]


def doc(doc_id, doc_type, *elements, contract_id=None, version=None):
    els = [ParsedElement(text=t, element_type=kind, clause_id=path[-1].split()[0],
                         heading_path=path, order=i, table=table)
           for i, (t, path, kind, table) in enumerate(elements)]
    return ParsedDocument(doc_id=doc_id, source_file=f"{doc_id}.pdf", parser="unstructured",
                          source=SourceInfo(doc_type=doc_type, contract_id=contract_id,
                                            version=version), elements=els)


def text(t, path):
    return (t, path, ElementType.TEXT, None)


def table(t, path):
    return (t.to_markdown(), path, ElementType.TABLE, t)


SIGNED = doc("signed1", DocType.SIGNED_CONTRACT,
             text("Liability of the Supplier is capped at the annual contract value.", LEGAL),
             text("The Supplier shall respond to P1 incidents within one hour.", SERVICE),
             text("Packaging shall be recyclable and free of PVC.", GREEN),
             contract_id="C-100")
MANUAL = doc("manual1", DocType.TECHNICAL_DOC,
             text("Field service teams respond to P1 incidents within four hours on site.",
                  SERVICE))

SLA = TableData(header=["Severity", "Initial response"],
                rows=[["P1", "two hours"], ["P2", "one day"]])
DRAFT = doc("draft1", DocType.CONTRACT_DRAFT,
            text("Supplier liability is capped at twice the annual contract value.", LEGAL),
            text("The Supplier shall respond to P1 incidents within two hours.", SERVICE),
            table(SLA, SERVICE),
            text("This Agreement starts on the effective date and runs for three years.",
                 ["1 Front Matter"]),
            contract_id="C-200")


@pytest.fixture
def model():
    return BagOfWords()


@pytest.fixture
def setup(tmp_path, model):
    embedder = Embedder(EmbedConfig(), model=model)
    store = VectorStore(VectorStoreConfig(path=tmp_path / "q", collection="kb"),
                        model_name=embedder.model_name, dimension=DIM)
    for d in (SIGNED, MANUAL):
        store.replace_documents(embedder.embed_chunks(chunk(d, run_id="ingest"), persist=True))
    yield store, embedder
    store.close()


@pytest.fixture
def retriever(setup):
    store, embedder = setup
    return Retriever(store, embedder)


def texts(hits):
    return [h.chunk.text for h in hits]



@pytest.fixture(autouse=True)
def _file_by_meaning(monkeypatch):
    """These tests cover filing by meaning (SECTION_ROUTING=contextual) with drafts that do
    not follow the contract template, so no section is fixed."""
    from contract_review.agents import master_agent
    from contract_review.pipeline.template import TemplateConfig
    monkeypatch.setattr(master_agent, "TemplateConfig",
                        lambda: TemplateConfig(routing="contextual", sections={}))

# ---------- Clause by clause ----------

def test_every_draft_clause_gets_matches_in_document_order(retriever):
    review = retriever.review_document(DRAFT)
    kinds = [m.draft.metadata.element_type for m in review.matches]
    assert kinds == [ElementType.TEXT, ElementType.TEXT, ElementType.TABLE_ROW,
                     ElementType.TABLE_ROW, ElementType.TEXT]       # whole table not a query
    assert all(m.hits for m in review.matches)


def test_best_match_is_the_similar_clause(retriever):
    service = retriever.review_document(DRAFT).matches[1]
    assert service.hits[0].chunk.text == "The Supplier shall respond to P1 incidents within " \
                                         "one hour."
    assert service.best_score == service.hits[0].score > service.hits[-1].score


def test_matches_stay_in_the_clause_section(retriever):
    for m in retriever.review_document(DRAFT).matches:
        if m.draft.metadata.section != Section.GENERAL:
            assert {h.chunk.metadata.section for h in m.hits} == {m.draft.metadata.section}


def test_general_clauses_search_every_section(retriever):
    general = retriever.review_document(DRAFT).matches[-1]
    assert general.draft.metadata.section == Section.GENERAL
    assert len({h.chunk.metadata.section for h in general.hits}) > 1


def test_same_section_can_be_switched_off(setup):
    store, embedder = setup
    r = Retriever(store, embedder, config=RetrieveConfig(same_section=False, top_k=10))
    service = r.review_document(DRAFT).matches[1]
    assert len({h.chunk.metadata.section for h in service.hits}) > 1


def test_technical_docs_are_evidence_too(retriever):
    service = retriever.review_document(DRAFT).matches[1]
    assert {h.chunk.metadata.doc_type for h in service.hits} >= {
        DocType.SIGNED_CONTRACT, DocType.TECHNICAL_DOC}


def test_top_k_and_min_score(setup):
    store, embedder = setup
    one = Retriever(store, embedder, config=RetrieveConfig(top_k=1)).review_document(DRAFT)
    assert all(len(m.hits) <= 1 for m in one.matches)
    strict = Retriever(store, embedder, config=RetrieveConfig(min_score=0.99))
    assert all(m.hits == [] for m in strict.review_document(DRAFT).matches)


def test_exclude_a_contract(retriever):
    review = retriever.review_document(DRAFT, exclude_contract_id="C-100")
    assert all(h.chunk.metadata.contract_id != "C-100" for m in review.matches for h in m.hits)


def test_grouping_by_clause_and_section(retriever):
    review = retriever.review_document(DRAFT)
    assert list(review.by_clause()) == ["2.3", "4.2", "1"]
    assert len(review.by_clause()["4.2"]) == 3                        # text + 2 table rows
    assert set(review.by_section()) == {Section.LEGAL, Section.SERVICE, Section.GENERAL}


# ---------- Drafts stay in memory ----------

def test_review_writes_nothing_to_the_store(setup, retriever):
    store, _ = setup
    before = store.count()
    retriever.review_document(DRAFT)
    assert store.count() == before


def test_only_drafts_are_reviewed(retriever):
    with pytest.raises(ValueError, match="not a draft"):
        retriever.review_document(SIGNED)


# ---------- Draft cache ----------

def test_same_draft_twice_is_served_from_memory(retriever, model):
    first = retriever.review_document(DRAFT)
    calls = model.calls
    assert retriever.review_document(DRAFT) is first and model.calls == calls


def test_changed_draft_is_reviewed_again(retriever):
    first = retriever.review_document(DRAFT)
    changed = DRAFT.model_copy(update={"doc_id": "draft1-v2"})       # new content, new id
    assert retriever.review_document(changed) is not first


def test_cache_keeps_only_the_latest_reviews(setup):
    store, embedder = setup
    r = Retriever(store, embedder, config=RetrieveConfig(cache_size=1))
    a = r.review_document(DRAFT)
    r.review_document(DRAFT.model_copy(update={"doc_id": "other"}))
    assert r.review_document(DRAFT) is not a                          # was forgotten


def test_cache_can_be_off_or_cleared(setup, retriever):
    store, embedder = setup
    off = Retriever(store, embedder, config=RetrieveConfig(cache_size=0))
    assert off.review_document(DRAFT) is not off.review_document(DRAFT)
    first = retriever.review_document(DRAFT)
    retriever.clear_cache()
    assert retriever.review_document(DRAFT) is not first


# ---------- Typed questions ----------

def test_ask(retriever):
    hits = retriever.ask("respond P1 incidents", sections=[Section.SERVICE], k=2)
    assert len(hits) == 2 and all(h.chunk.metadata.section == Section.SERVICE for h in hits)


def test_empty_question_refused(retriever):
    with pytest.raises(ValueError, match="empty"):
        retriever.ask("  ")


# ---------- Wiring and settings ----------

def test_store_and_embedder_must_use_the_same_model(setup):
    store, _ = setup
    other = Embedder(EmbedConfig(model_name="other/model"), model=BagOfWords())
    with pytest.raises(ValueError, match="store was built with"):
        Retriever(store, other)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"top_k": 0}, "top_k must be 1 or more"),
    ({"min_score": 2.0}, "min_score must be between"),
    ({"cache_size": -1}, "cache_size must be 0 or more"),
    ({"doc_types": (DocType.CONTRACT_DRAFT,)}, "drafts are not evidence"),
])
def test_impossible_settings_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        RetrieveConfig(**kwargs)


@pytest.fixture
def env(monkeypatch, tmp_path):
    for var in ENV_NAMES.values():
        monkeypatch.delenv(var, raising=False)
    yield tmp_path / ".env"
    for var in ENV_NAMES.values():
        os.environ.pop(var, None)


def test_from_env(env):
    assert RetrieveConfig.from_env(env) == RetrieveConfig()
    env.write_text("RETRIEVE_TOP_K=3\nRETRIEVE_MIN_SCORE=0.4\nRETRIEVE_SAME_SECTION=false\n"
                   "RETRIEVE_CACHE_SIZE=4\n")
    cfg = RetrieveConfig.from_env(env)
    assert (cfg.top_k, cfg.min_score, cfg.same_section, cfg.cache_size) == (3, 0.4, False, 4)


def test_hybrid_settings_from_env(env):
    env.write_text("RETRIEVE_HYBRID=false\nRETRIEVE_PREFETCH=30\n")
    cfg = RetrieveConfig.from_env(env)
    assert (cfg.hybrid, cfg.prefetch) == (False, 30)
    import os
    os.environ.pop("RETRIEVE_HYBRID", None)            # the first file set it
    env.write_text("RETRIEVE_HYBRID=maybe\n")
    with pytest.raises(ValueError, match="RETRIEVE_HYBRID must be true or false"):
        RetrieveConfig.from_env(env)


@pytest.mark.parametrize(("line", "message"), [
    ("RETRIEVE_TOP_K=few", "RETRIEVE_TOP_K must be a whole number"),
    ("RETRIEVE_MIN_SCORE=high", "RETRIEVE_MIN_SCORE must be a number"),
    ("RETRIEVE_SAME_SECTION=sometimes", "RETRIEVE_SAME_SECTION must be true or false"),
])
def test_bad_env_values(env, line, message):
    env.write_text(line + "\n")
    with pytest.raises(ValueError, match=message):
        RetrieveConfig.from_env(env)


def test_project_env_is_valid(env, monkeypatch):
    """The project's own .env loads without errors (its values may differ from the defaults)."""
    import os
    from pathlib import Path
    project_env = Path(__file__).resolve().parents[2] / ".env"
    if not project_env.is_file():
        pytest.skip("no .env in the project root")
    monkeypatch.setattr(os, "environ", dict(os.environ))   # values from .env stay in this test
    RetrieveConfig.from_env(project_env)


# ---------- The sample contract end to end ----------

def test_sample_contract_against_itself(contract_draft_pdf, tmp_path, model):
    """Ingest the sample as a signed contract, review it as a draft: every clause must find
    itself as the best match, in its own section."""
    pytest.importorskip("unstructured")
    from contract_review.pipeline.parse import ParseConfig, parse
    from contract_review.pipeline.parsers.backend import PartitionConfig

    fast = ParseConfig(partition=PartitionConfig(strategy="fast"))
    kb_root = tmp_path / "kb"
    (kb_root / "signed").mkdir(parents=True)
    signed_pdf = kb_root / "signed" / "contract.pdf"
    signed_pdf.write_bytes(Path(contract_draft_pdf).read_bytes())

    embedder = Embedder(EmbedConfig(), model=model)
    with VectorStore(VectorStoreConfig(path=tmp_path / "q2", collection="kb"),
                     model_name=embedder.model_name, dimension=DIM) as store:
        signed = parse(signed_pdf, SourceInfo(doc_type=DocType.SIGNED_CONTRACT,
                                              contract_id="C-1"), root=kb_root, config=fast)
        store.replace_documents(embedder.embed_chunks(chunk(signed, run_id="i"), persist=True))
        review = Retriever(store, embedder, parse_config=fast).review_draft(contract_draft_pdf)

        assert review.matches and store.count() == len(chunk(signed, run_id="i"))
        for m in review.matches:
            best = m.hits[0]
            assert best.chunk.text == m.draft.text and best.score == pytest.approx(1, abs=1e-4)
            assert best.chunk.metadata.section == m.draft.metadata.section
