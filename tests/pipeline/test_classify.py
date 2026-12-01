"""classify.py: a draft clause's section is decided by what it says, never by its heading.

Real Qdrant (local mode, temporary folder) and a fake "bag of words" model: texts that share
words get similar vectors, so which team should win is predictable - offline, no download.
The knowledge base is labelled by folder (document_mapping), like the real one.
"""
import os
import re
import zlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from contract_review.common.models import (  # noqa: E402
    DocType,
    ElementType,
    ParsedDocument,
    ParsedElement,
    Section,
    SourceInfo,
)
from contract_review.pipeline.chunk import chunk  # noqa: E402
from contract_review.pipeline.classify import (  # noqa: E402
    ClassifyConfig,
    SectionClassifier,
    clause_key,
    evaluate,
    main,
    render_sections,
)
from contract_review.pipeline.embed import EmbedConfig, Embedder  # noqa: E402
from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig  # noqa: E402

DIM = 128
# The fake model's similarities are lower than bge's: "not really similar" starts lower.
CFG = ClassifyConfig(min_similarity=0.3)
NAMES = {Section.LEGAL: "Legal", Section.MANUFACTURING: "Manufacturing",
         Section.SERVICE: "Service", Section.SUSTAINABILITY: "Sustainability",
         Section.GENERAL: "General (team not certain)"}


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


def doc(doc_id, doc_type, texts, section=None, path=None):
    els = [ParsedElement(text=t, element_type=ElementType.TEXT, order=i,
                         heading_path=(path or [f"{i + 1} Part"]),
                         clause_id=(path or [f"{i + 1} Part"])[-1].split()[0])
           for i, t in enumerate(texts)]
    return ParsedDocument(doc_id=doc_id, source_file=f"{doc_id}.pdf", parser="unstructured",
                          source=SourceInfo(doc_type=doc_type, section_hint=section),
                          elements=els)


# Knowledge base: two documents per team, filed by folder. The headings are deliberately
# neutral ("1 Part"), so only the words of the text can tell the teams apart.
KB = [
    doc("legal_a", DocType.SIGNED_CONTRACT, section=Section.LEGAL, texts=[
        "liability cap indemnity damages limitation consequential loss",
        "indemnity claims damages liability insurance limitation"]),
    doc("legal_b", DocType.TECHNICAL_DOC, section=Section.LEGAL, texts=[
        "liability damages indemnity limitation cap gross negligence"]),
    doc("service_a", DocType.SIGNED_CONTRACT, section=Section.SERVICE, texts=[
        "incident response hours availability uptime service credits",
        "maintenance visits spare parts response hours technicians"]),
    doc("service_b", DocType.TECHNICAL_DOC, section=Section.SERVICE, texts=[
        "uptime availability incident response service credits hours"]),
    doc("green_a", DocType.TECHNICAL_DOC, section=Section.SUSTAINABILITY, texts=[
        "emissions carbon recycled packaging scope reporting environmental"]),
    doc("green_b", DocType.TECHNICAL_DOC, section=Section.SUSTAINABILITY, texts=[
        "carbon emissions environmental reporting recycled materials scope"]),
]


@pytest.fixture
def setup(tmp_path):
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    config = VectorStoreConfig(path=tmp_path / "q", collection="kb")
    store = VectorStore(config, model_name=embedder.model_name, dimension=DIM)
    for d in KB:
        store.replace_documents(embedder.embed_chunks(chunk(d, run_id="i"), persist=True))
    yield store, embedder, config
    store.close()


def classify(setup, *texts_with_paths, config=CFG):
    store, embedder, _ = setup
    els = [ParsedElement(text=t, element_type=ElementType.TEXT, order=i, heading_path=p,
                         clause_id=p[-1].split()[0] if p else None)
           for i, (t, p) in enumerate(texts_with_paths)]
    draft = ParsedDocument(doc_id="draft", source_file="draft.pdf", parser="unstructured",
                           source=SourceInfo(doc_type=DocType.CONTRACT_DRAFT), elements=els)
    embedded = embedder.embed_chunks(chunk(draft, run_id="d"))
    return SectionClassifier(store, config).classify(embedded)


# ---------- Decisions ----------

def test_meaning_decides_not_the_heading(setup):
    """The heading says 'Service', the text is about liability: the clause is Legal."""
    _, (d,) = classify(setup, ("liability cap indemnity damages limitation",
                               ["7 Service Commitments"]))
    assert d.section == Section.LEGAL and d.confidence >= 0.6
    assert d.title == "Clause 7 - Service Commitments"


def test_unusual_headings_are_classified_too(setup):
    _, decisions = classify(
        setup, ("incident response hours uptime availability", ["A Operations"]),
        ("carbon emissions reporting recycled packaging", ["B Our Planet"]))
    assert [d.section for d in decisions] == [Section.SERVICE, Section.SUSTAINABILITY]


def test_every_chunk_gets_the_clause_decision(setup):
    chunks, (d,) = classify(setup, ("liability cap indemnity damages and limitation", ["3 Risk"]),
                            ("consequential loss insurance claims are excluded", ["3 Risk"]))
    assert len(chunks) == 2 and d.chunk_ids == [c.chunk.metadata.chunk_id for c in chunks]
    for e in chunks:
        m = e.chunk.metadata
        assert m.section == Section.LEGAL
        assert m.classification_method.value == "semantic_similarity"
        assert m.classification_confidence == pytest.approx(d.confidence, abs=1e-4)


def test_below_the_limit_is_general_with_the_reason(setup):
    """Half legal, half service words: neither team reaches 0.60."""
    _, (d,) = classify(setup, ("damages indemnity cap response availability credits",
                               ["9 Mixed"]))
    assert d.section == Section.GENERAL and d.best in (Section.LEGAL, Section.SERVICE)
    assert d.confidence < 0.6
    assert d.reason == f"closest team is {d.best.value} at {d.confidence:.2f}, below 0.60"


def test_the_limit_comes_from_the_config(setup):
    text = ("damages indemnity cap response availability credits", ["9 Mixed"])
    _, (d,) = classify(setup, text)
    _, (lenient,) = classify(setup, text, config=ClassifyConfig(
        min_similarity=0.3, general_below=d.confidence - 0.01))
    assert d.section == Section.GENERAL and lenient.section == d.best


def test_nothing_similar_is_general(setup):
    _, (d,) = classify(setup, ("bananas oranges apples pears grapes", ["2 Fruit"]))
    assert d.section == Section.GENERAL and d.confidence < 0.6
    assert d.unmatched > 0.5 or d.best is None


def test_shares_add_up_to_one(setup):
    _, (d,) = classify(setup, ("liability cap indemnity damages", ["3 Risk"]))
    assert sum(d.shares.values()) + d.unmatched == pytest.approx(1.0)


def test_empty_knowledge_base_gives_general(tmp_path):
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    with VectorStore(VectorStoreConfig(path=tmp_path / "e"), model_name=embedder.model_name,
                     dimension=DIM) as store:
        draft = doc("d", DocType.CONTRACT_DRAFT, ["liability cap"])
        _, (d,) = SectionClassifier(store, CFG).classify(embedder.embed_chunks(chunk(draft,
                                                                                run_id="d")))
    assert d.section == Section.GENERAL and d.best is None and d.confidence == 0.0
    assert d.reason == "no similar passage in the knowledge base"


def test_a_part_that_belongs_elsewhere_is_noted(setup):
    _, (d,) = classify(setup,
                       ("liability cap indemnity damages limitation consequential",
                        ["6 Schedules"]),
                       ("liability damages indemnity insurance claims limitation",
                        ["6 Schedules"]),
                       ("carbon emissions environmental reporting recycled scope",
                        ["6 Schedules"]))
    assert d.section == Section.LEGAL
    assert [(s, round(c, 1) >= 0.6) for _, s, c in d.stray_parts] == [
        (Section.SUSTAINABILITY, True)]


def test_duplicate_passages_vote_once(setup):
    """Five more copies of a passage already in the knowledge base add no votes."""
    store, embedder, _ = setup
    text = ("liability damages indemnity limitation", ["3 Risk"])
    _, (before,) = classify(setup, text)
    copies = [doc(f"copy{i}", DocType.TECHNICAL_DOC,
                  ["liability cap indemnity damages limitation consequential loss"],
                  section=Section.LEGAL) for i in range(5)]
    for d in copies:
        store.replace_documents(embedder.embed_chunks(chunk(d, run_id="i"), persist=True))
    _, (after,) = classify(setup, text)
    assert after.voters == before.voters
    assert after.shares == pytest.approx(before.shares)


def test_a_weak_part_does_not_outvote_a_strong_one():
    """A short table row that finds little must not drag a clearly matching clause down."""
    from contract_review.pipeline.classify import Scores, _average
    strong = Scores({Section.LEGAL: 0.98, Section.SERVICE: 0.0, Section.MANUFACTURING: 0.0,
                     Section.SUSTAINABILITY: 0.0}, 20, 0.02, 0.9)
    weak = Scores({Section.LEGAL: 0.1, Section.SERVICE: 0.0, Section.MANUFACTURING: 0.0,
                   Section.SUSTAINABILITY: 0.0}, 20, 0.9, 0.6)
    clause = _average([strong, weak])
    assert clause.best == (Section.LEGAL, pytest.approx(0.98, abs=0.01))
    assert clause.unmatched == 0.02
    assert sum(clause.shares.values()) + clause.unmatched == pytest.approx(1.0)


def test_one_search_per_part_with_candidates(setup):
    store, embedder, _ = setup
    els = [ParsedElement(text=t, element_type=ElementType.TEXT, order=i, heading_path=["3 Risk"],
                         clause_id="3") for i, t in enumerate(
        ["liability cap indemnity damages and limitation", "consequential loss insurance "
         "claims are excluded here"])]
    d = ParsedDocument(doc_id="d", source_file="d.pdf", parser="unstructured",
                       source=SourceInfo(doc_type=DocType.CONTRACT_DRAFT), elements=els)
    embedded = embedder.embed_chunks(chunk(d, run_id="d"))
    _, decisions, pools = SectionClassifier(store, CFG).classify(embedded,
                                                                 with_candidates=True)
    assert set(pools) == {e.chunk.metadata.chunk_id for e in embedded}
    assert all(len(hits) > 0 for hits in pools.values())


# ---------- Clauses ----------

def test_clauses_follow_the_drafts_headings():
    from types import SimpleNamespace
    a = SimpleNamespace(metadata=SimpleNamespace(heading_path=["4 X", "4.2 Y"], chunk_id="a"))
    b = SimpleNamespace(metadata=SimpleNamespace(heading_path=[], chunk_id="b"))
    assert clause_key(a) == ("4 X", "4.2 Y") and clause_key(b) == ("#", "b")


# ---------- Report text ----------

def test_report_lists_every_clause_with_its_confidence(setup):
    _, decisions = classify(setup,
                            ("liability cap indemnity damages", ["7 Service Commitments"]),
                            ("bananas oranges apples pears", ["8 Fruit"]))
    lines = render_sections(decisions, NAMES, 0.60)
    text = "\n".join(lines)
    assert re.search(r"^- Clause 7 - Service Commitments: Legal \((0|1)\.\d\d\)$", text, re.M)
    assert re.search(r"^- Clause 8 - Fruit: General \(0\.\d\d\)\n    Reason: nothing in the "
                     r"knowledge base is close to it \(closest passage 0\.\d\d similar\)\.$",
                     text, re.M)
    assert "Below 0.60 a clause is General" in " ".join(text.split())
    assert "Votes" not in text and "Reason" not in text.split("Clause 8")[0]


# ---------- Settings ----------

def test_settings_from_env(tmp_path, monkeypatch):
    for var in ("CLASSIFY_GENERAL_BELOW", "CLASSIFY_NEIGHBOURS", "CLASSIFY_TEMPERATURE",
                "CLASSIFY_MIN_SIMILARITY"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / "t.env"
    env.write_text("CLASSIFY_GENERAL_BELOW=0.7\nCLASSIFY_NEIGHBOURS=10\n"
                   "CLASSIFY_TEMPERATURE=0.1\nCLASSIFY_MIN_SIMILARITY=0.5\n")
    c = ClassifyConfig.from_env(env)
    assert (c.general_below, c.neighbours, c.temperature, c.min_similarity) == (0.7, 10, 0.1,
                                                                                0.5)
    for var in ("CLASSIFY_GENERAL_BELOW", "CLASSIFY_NEIGHBOURS", "CLASSIFY_TEMPERATURE",
                "CLASSIFY_MIN_SIMILARITY"):
        os.environ.pop(var, None)
    assert ClassifyConfig.from_env(tmp_path / "missing.env") == ClassifyConfig()


@pytest.mark.parametrize("kw", [{"general_below": 1.5}, {"neighbours": 0},
                                {"temperature": 0}])
def test_impossible_settings_are_refused(kw):
    with pytest.raises(ValueError):
        ClassifyConfig(**kw)


def test_project_env_has_the_settings():
    from pathlib import Path
    env = Path(__file__).resolve().parents[2] / ".env"
    if not env.exists():
        pytest.skip("no .env in the project")
    text = env.read_text(encoding="utf-8")
    assert "CLASSIFY_GENERAL_BELOW=0.60" in text


# ---------- Measuring it on the knowledge base ----------

def test_evaluate_on_the_knowledge_base(setup):
    store, embedder, config = setup
    store.close()
    result = evaluate(config, CFG, model_name=embedder.model_name, dimension=DIM)
    assert result["chunks"] == 8
    assert result["filed"] + result["general"] == 8
    assert result["right"] == result["filed"]          # distinct vocabularies: no mistakes


def test_evaluate_command(setup, tmp_path, capsys, monkeypatch):
    store, _, config = setup
    store.close()
    for var in ("VECTOR_STORE_PATH", "VECTOR_COLLECTION", "EMBED_MODEL",
                "CLASSIFY_MIN_SIMILARITY"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / "t.env"
    env.write_text(f"VECTOR_STORE_PATH={config.path}\nVECTOR_COLLECTION=kb\n"
                   "EMBED_MODEL=BAAI/bge-small-en-v1.5\nCLASSIFY_MIN_SIMILARITY=0.3\n")
    assert main(["--env-file", str(env)]) == 0
    out = capsys.readouterr().out
    assert "Checked 8 knowledge-base chunk(s)" in out
    assert "At CLASSIFY_GENERAL_BELOW=0.60:" in out and "Accuracy" in out
    for var in ("VECTOR_STORE_PATH", "VECTOR_COLLECTION", "EMBED_MODEL",
                "CLASSIFY_MIN_SIMILARITY"):
        os.environ.pop(var, None)
