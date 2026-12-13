"""agents/: the master agent hands the draft's clauses to four section agents in parallel.

Real Qdrant (local mode, temporary folder) and a fake "bag of words" embedding model, so
which passage should win is predictable - offline, no model download.
"""
import re
import threading
import zlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from contract_review.agents.master_agent import MasterAgent  # noqa: E402
from contract_review.agents.section_agent import BM25, SectionAgent, tokens  # noqa: E402
from contract_review.common.models import (  # noqa: E402
    DocType,
    ElementType,
    ParsedDocument,
    ParsedElement,
    Section,
    SourceInfo,
)
from contract_review.pipeline.chunk import chunk  # noqa: E402
from contract_review.pipeline.classify import ClassifyConfig  # noqa: E402
from contract_review.pipeline.embed import EmbedConfig, Embedder  # noqa: E402
from contract_review.pipeline.retrieve import RetrieveConfig  # noqa: E402
from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig  # noqa: E402

DIM = 128
CLASSIFY = ClassifyConfig(min_similarity=0.3)        # the fake model's similarities are lower


class BagOfWords:
    max_seq_length, tokenizer = 512, None

    def get_sentence_embedding_dimension(self):
        return DIM

    def encode(self, texts, **kw):
        out = []
        for t in texts:
            v = np.zeros(DIM)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[zlib.crc32(w.encode()) % DIM] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)


def doc(doc_id, doc_type, texts, section=None, contract_id=None):
    els = [ParsedElement(text=t, element_type=ElementType.TEXT, order=i,
                         heading_path=[f"{i + 1} Part"], clause_id=str(i + 1))
           for i, t in enumerate(texts)]
    return ParsedDocument(doc_id=doc_id, source_file=f"{doc_id}.pdf", parser="unstructured",
                          source=SourceInfo(doc_type=doc_type, section_hint=section,
                                            contract_id=contract_id), elements=els)


KB = [
    doc("legal", DocType.SIGNED_CONTRACT, section=Section.LEGAL, contract_id="C-1", texts=[
        "liability cap indemnity damages limitation consequential loss",
        "indemnity claims damages liability insurance limitation"]),
    doc("legal_old", DocType.SIGNED_CONTRACT, section=Section.LEGAL, contract_id="C-9",
        texts=["liability cap indemnity damages limitation unlimited"]),
    doc("service", DocType.SIGNED_CONTRACT, section=Section.SERVICE, texts=[
        "incident response hours availability uptime service credits",
        "maintenance visits spare parts response hours technicians"]),
    doc("factory", DocType.TECHNICAL_DOC, section=Section.MANUFACTURING, texts=[
        "inspection tooling quality production batch tolerances"]),
    doc("green", DocType.TECHNICAL_DOC, section=Section.SUSTAINABILITY, texts=[
        "emissions carbon recycled packaging scope reporting environmental"]),
    doc("misc", DocType.TECHNICAL_DOC, section=Section.GENERAL, texts=[   # no team folder
        "notices addresses writing signature counterparts governing"]),
]


@pytest.fixture
def setup(tmp_path):
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    store = VectorStore(VectorStoreConfig(path=tmp_path / "q", collection="kb"),
                        model_name=embedder.model_name, dimension=DIM)
    for d in KB:
        store.replace_documents(embedder.embed_chunks(chunk(d, run_id="i"), persist=True))
    yield store, embedder
    store.close()


def draft(*texts):
    return doc("draft", DocType.CONTRACT_DRAFT, list(texts))


def master(setup, classify=CLASSIFY, **config):
    store, embedder = setup
    return MasterAgent(store, embedder, config=RetrieveConfig(**config),
                       classify_config=classify)



@pytest.fixture(autouse=True)
def _file_by_meaning(monkeypatch):
    """These tests cover filing by meaning (SECTION_ROUTING=contextual) with drafts that do
    not follow the contract template, so no section is fixed."""
    from contract_review.agents import master_agent
    from contract_review.pipeline.template import TemplateConfig
    monkeypatch.setattr(master_agent, "TemplateConfig",
                        lambda: TemplateConfig(routing="contextual", sections={}))

# ---------- Keyword search ----------

def test_bm25_prefers_rare_matching_words():
    from types import SimpleNamespace as NS
    chunks = [NS(text=t, metadata=NS(heading_path=[])) for t in
              ["the supplier shall deliver goods", "iso 14001 certification is required",
               "the supplier shall pay invoices"]]
    index = BM25(chunks)
    assert [i for i, _ in index.top("ISO 14001 certificate", 3)] == [1]
    assert index.top("unrelated words", 3) == []


def test_tokens_keep_codes_and_drop_filler():
    assert tokens("The P1 response within ISO-14001 and 99.5 %") == [
        "p1", "response", "iso-14001", "99.5"]


# ---------- One section agent ----------

def test_an_agent_searches_only_its_own_section(setup):
    store, embedder = setup
    agent = SectionAgent(Section.SERVICE, store)
    e = embedder.embed_chunks(chunk(draft("liability cap indemnity damages limitation"),
                                    run_id="d"))
    (m,), run = agent.search(e)
    assert {h.chunk.metadata.section for h in m.hits} == {Section.SERVICE}
    assert run.agent == "service agent" and run.clauses == 1


def test_hits_are_shown_most_similar_first(setup):
    store, embedder = setup
    e = embedder.embed_chunks(chunk(draft("liability damages indemnity insurance claims"),
                                    run_id="d"))
    (m,), _ = SectionAgent(Section.LEGAL, store).search(e)
    scores = [h.score for h in m.hits]
    assert scores == sorted(scores, reverse=True) and m.best_score == scores[0]


def test_keywords_bring_in_a_passage_the_vector_search_missed(setup):
    """With room for one dense candidate only, BM25 adds the passage sharing the rare
    word 'unlimited' - hybrid finds what meaning alone left out."""
    store, embedder = setup
    e = embedder.embed_chunks(chunk(draft("unlimited liability"), run_id="d"))
    dense_only = SectionAgent(Section.LEGAL, store,
                              RetrieveConfig(hybrid=False, prefetch=1, top_k=1))
    hybrid = SectionAgent(Section.LEGAL, store, RetrieveConfig(prefetch=1, top_k=3))
    (d,), _ = dense_only.search(e)
    (h,), _ = hybrid.search(e)
    assert len(d.hits) == 1
    assert any("unlimited" in x.chunk.text for x in h.hits)
    assert all(-1.0 <= x.score <= 1.0 for x in h.hits)          # cosine, not RRF


def test_excluded_contract_is_left_out_of_both_searches(setup):
    store, embedder = setup
    e = embedder.embed_chunks(chunk(draft("unlimited liability cap"), run_id="d"))
    (m,), _ = SectionAgent(Section.LEGAL, store).search(e, exclude_contract_id="C-9")
    assert all(h.chunk.metadata.contract_id != "C-9" for h in m.hits)


def test_there_is_no_general_section_agent(setup):
    with pytest.raises(ValueError, match="no General agent"):
        SectionAgent(Section.GENERAL, setup[0])


# ---------- The master agent ----------

def test_master_hands_each_team_its_clauses(setup):
    review = master(setup).review_document(draft(
        "liability cap indemnity damages limitation consequential",
        "incident response hours uptime availability credits",
        "inspection tooling quality production batch",
        "carbon emissions reporting recycled packaging"))
    runs = {r.agent: r.clauses for r in review.agent_runs}
    assert runs == {"legal agent": 1, "manufacturing agent": 1, "service agent": 1,
                    "sustainability agent": 1}
    for m in review.matches:
        assert {h.chunk.metadata.section for h in m.hits} == {m.draft.metadata.section}


def test_general_clauses_go_to_all_four_agents_and_the_kb_general_part(setup):
    strict = ClassifyConfig(min_similarity=0.6)       # no team passage is close enough
    review = master(setup, classify=strict).review_document(draft(
        "notices addresses writing signature counterparts governing"))
    (m,) = review.matches
    assert m.draft.metadata.section == Section.GENERAL
    runs = {r.agent: r.clauses for r in review.agent_runs}
    assert runs == {"legal agent": 1, "manufacturing agent": 1, "service agent": 1,
                    "sustainability agent": 1, "master (General)": 1}
    assert m.hits[0].chunk.metadata.doc_id == "misc"           # found in the KB's General


def test_five_parts_after_combining(setup):
    review = master(setup).review_document(draft(
        "liability cap indemnity damages limitation consequential",
        "incident response hours uptime availability credits",
        "inspection tooling quality production batch",
        "carbon emissions reporting recycled packaging",
        "bananas oranges apples pears grapes"))
    assert set(review.by_section()) == {Section.LEGAL, Section.SERVICE,
                                        Section.MANUFACTURING, Section.SUSTAINABILITY,
                                        Section.GENERAL}
    assert [m.draft.text for m in review.matches][-1].startswith("bananas")  # draft order


def test_agents_run_in_parallel_threads(setup, monkeypatch):
    seen, barrier = set(), threading.Barrier(4, timeout=5)
    original = SectionAgent.search

    def spy(self, embedded, **kw):
        seen.add(threading.get_ident())
        barrier.wait()                    # only passes if all four are running at once
        return original(self, embedded, **kw)
    monkeypatch.setattr(SectionAgent, "search", spy)
    master(setup).review_document(draft(
        "liability cap indemnity damages limitation consequential",
        "incident response hours uptime availability credits",
        "inspection tooling quality production batch",
        "carbon emissions reporting recycled packaging"))
    assert len(seen) == 4


def test_master_records_its_steps(setup):
    review = master(setup).review_document(draft("liability cap indemnity damages"))
    assert set(review.timings) == {"chunk_and_embed", "search_and_classify", "section_agents"}


def test_one_passage_appears_once_per_clause(setup):
    review = master(setup, top_k=10).review_document(draft("bananas oranges liability"))
    ids = [h.chunk.metadata.chunk_id for h in review.matches[0].hits]
    assert len(ids) == len(set(ids))


def test_same_section_off_sends_every_clause_to_every_agent(setup):
    review = master(setup, same_section=False).review_document(
        draft("liability cap indemnity damages limitation consequential"))
    assert len(review.agent_runs) == 5                          # 4 agents + KB General


# ---------- One vector search per draft part ----------

def test_each_draft_part_is_searched_once(setup, monkeypatch):
    store, _ = setup
    calls = []
    original = VectorStore.search

    def counting(self, vector, **kw):
        calls.append(kw.get("sections"))
        return original(self, vector, **kw)
    monkeypatch.setattr(VectorStore, "search", counting)
    review = master(setup).review_document(draft(
        "liability cap indemnity damages limitation consequential",
        "incident response hours uptime availability credits",
        "bananas oranges apples pears grapes"))                  # one General part too
    assert len(calls) == len(review.matches) == 3
    assert calls == [None, None, None]                          # the whole knowledge base


def test_agent_uses_the_masters_candidates_without_searching(setup, monkeypatch):
    store, embedder = setup
    e = embedder.embed_chunks(chunk(draft("liability cap indemnity damages"), run_id="d"))
    pool = {x.chunk.metadata.chunk_id: store.search(x.vector, k=40) for x in e}
    monkeypatch.setattr(VectorStore, "search",
                        lambda *a, **k: pytest.fail("the agent searched again"))
    (m,), _ = SectionAgent(Section.LEGAL, store).search(e, candidates=pool)
    assert m.hits and {h.chunk.metadata.section for h in m.hits} == {Section.LEGAL}
