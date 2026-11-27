"""embed.py: chunks -> vectors.

Most tests use a small fake model (8-dimensional, deterministic, counts its calls): the
logic is checked exactly, offline, in a fraction of a second. The real bge-small test is
opt-in (RUN_EMBED=1): it downloads the model on first use.
"""
import hashlib
import math
import os
import sys
import types

import pytest

np = pytest.importorskip("numpy")   # installed with sentence-transformers

from contract_review.common.models import Chunk as ChunkModel  # noqa: E402
from contract_review.common.models import (  # noqa: E402
    ClassificationMethod,
    DocType,
    ElementType,
    Section,
)
from contract_review.pipeline.embed import (  # noqa: E402
    BGE_QUERY_INSTRUCTION,
    ENV_NAMES,
    EmbedConfig,
    Embedder,
    EmbedError,
    embedding_text,
)

SERVICE = ["4 Service Terms", "4.2 Service Levels; Reporting; Remedies"]


class FakeModel:
    """Stands in for SentenceTransformer: vector from a hash of the text, 1 token per word."""
    max_seq_length = 40

    def __init__(self):
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int] = []
        self.tokenizer = lambda text, add_special_tokens=True: {
            "input_ids": [0] * (len(text.split()) + 2)}

    def get_sentence_embedding_dimension(self):
        return 8

    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy,
               show_progress_bar):
        self.calls.append(list(texts))
        self.batch_sizes.append(batch_size)
        out = []
        for t in texts:
            raw = np.frombuffer(hashlib.sha256(t.encode()).digest()[:8], dtype=np.uint8)
            v = raw.astype(np.float32) + 1
            out.append(v / np.linalg.norm(v) if normalize_embeddings else v)
        return np.array(out)


def make_chunk(text, index=0, path=SERVICE, doc_type=DocType.SIGNED_CONTRACT):
    return ChunkModel.create(
        text, doc_id="doc1", chunk_index=index, source_file="legal/c.pdf", doc_type=doc_type,
        section=Section.SERVICE, classification_method=ClassificationMethod.HEADING_RULE,
        classification_confidence=1.0, clause_id="4.2", heading_path=path,
        element_type=ElementType.TEXT, run_id="r")


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def embedder(model):
    return Embedder(EmbedConfig(), model=model)


CLAUSE = "The Supplier shall respond to P1 incidents within one hour."


# ---------- What is embedded ----------

def test_heading_path_goes_in_front():
    assert embedding_text(make_chunk(CLAUSE)) == (
        "4 Service Terms > 4.2 Service Levels; Reporting; Remedies | " + CLAUSE)


def test_no_prefix_without_path_or_when_switched_off():
    assert embedding_text(make_chunk(CLAUSE, path=[])) == CLAUSE
    assert embedding_text(make_chunk(CLAUSE), context_prefix=False) == CLAUSE


def test_embedded_chunk_keeps_chunk_vector_and_text(embedder):
    (e,) = embedder.embed_chunks([make_chunk(CLAUSE)])
    assert e.chunk.text == CLAUSE and e.embedding_text.endswith(CLAUSE)
    assert len(e.vector) == 8 and math.isclose(sum(x * x for x in e.vector), 1.0, rel_tol=1e-5)


def test_order_is_kept(embedder):
    chunks = [make_chunk(f"Clause number {i} applies to all deliveries.", i) for i in range(5)]
    out = embedder.embed_chunks(chunks)
    assert [e.chunk.metadata.chunk_index for e in out] == list(range(5))


# ---------- Drafts and knowledge base: the same encoding ----------

def test_draft_and_knowledge_base_clauses_are_embedded_the_same_way(embedder):
    kb = embedder.embed_chunks([make_chunk(CLAUSE, doc_type=DocType.SIGNED_CONTRACT)])[0]
    draft = embedder.embed_chunks([make_chunk(CLAUSE, doc_type=DocType.CONTRACT_DRAFT)])[0]
    assert kb.vector == draft.vector


def test_only_typed_queries_get_the_search_instruction(embedder, model):
    embedder.embed_query("P1 response time")
    assert model.calls[-1] == [BGE_QUERY_INSTRUCTION + "P1 response time"]
    assert embedder.embed_query("P1 response time") != embedder.embed_documents(
        ["P1 response time"])[0]


# ---------- Cache ----------

def test_same_text_is_embedded_once(embedder, model):
    embedder.embed_chunks([make_chunk(CLAUSE), make_chunk(CLAUSE, 1)])     # duplicate in a call
    embedder.embed_chunks([make_chunk(CLAUSE, 2)])                          # and a later call
    assert sum(len(c) for c in model.calls) == 1


def test_knowledge_base_vectors_survive_a_restart(tmp_path):
    first_model = FakeModel()
    Embedder(EmbedConfig(cache_dir=tmp_path), model=first_model).embed_chunks(
        [make_chunk(CLAUSE)], persist=True)
    second_model = FakeModel()
    again = Embedder(EmbedConfig(cache_dir=tmp_path), model=second_model)
    again.embed_chunks([make_chunk(CLAUSE)])
    assert second_model.calls == []                                    # read from disk


def test_drafts_are_never_written_to_disk(tmp_path):
    Embedder(EmbedConfig(cache_dir=tmp_path), model=FakeModel()).embed_chunks(
        [make_chunk(CLAUSE, doc_type=DocType.CONTRACT_DRAFT)])           # persist=False
    second_model = FakeModel()
    Embedder(EmbedConfig(cache_dir=tmp_path), model=second_model).embed_chunks(
        [make_chunk(CLAUSE)])
    assert len(second_model.calls) == 1                                # nothing was stored


def test_no_cache_folder_means_nothing_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Embedder(EmbedConfig(), model=FakeModel()).embed_chunks([make_chunk(CLAUSE)], persist=True)
    assert list(tmp_path.iterdir()) == []


def test_cache_is_per_model(tmp_path):
    Embedder(EmbedConfig(cache_dir=tmp_path), model=FakeModel()).embed_chunks(
        [make_chunk(CLAUSE)], persist=True)
    other = FakeModel()
    Embedder(EmbedConfig(model_name="other/model", cache_dir=tmp_path), model=other).embed_chunks(
        [make_chunk(CLAUSE)])
    assert len(other.calls) == 1                     # another model's vectors are not reused


# ---------- Model handling ----------

def test_batch_size_is_passed(model):
    Embedder(EmbedConfig(batch_size=4), model=model).embed_chunks([make_chunk(CLAUSE)])
    assert model.batch_sizes == [4]


def test_dimension(embedder):
    assert embedder.dimension == 8


def test_too_long_chunk_is_reported(embedder, caplog):
    long_chunk = make_chunk(" ".join(["word"] * 45))
    embedder.embed_chunks([long_chunk, make_chunk(CLAUSE, 1)])
    assert embedder.truncated == [long_chunk.metadata.chunk_id]
    assert "longer than the model reads" in caplog.text


def test_model_download_failure_is_explained(monkeypatch):
    fake_module = types.ModuleType("sentence_transformers")

    def broken(name, device):
        raise OSError("couldn't connect to huggingface.co")
    fake_module.SentenceTransformer = broken
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    with pytest.raises(EmbedError, match="first run needs internet access to huggingface.co"):
        Embedder(EmbedConfig()).embed_chunks([make_chunk(CLAUSE)])


def test_model_is_loaded_lazily(monkeypatch):
    fake_module = types.ModuleType("sentence_transformers")
    loaded = []
    fake_module.SentenceTransformer = lambda name, device: loaded.append(name) or FakeModel()
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    e = Embedder(EmbedConfig(device="cpu"))
    assert loaded == []                                  # creating an Embedder is cheap
    e.embed_chunks([make_chunk(CLAUSE)])
    e.embed_chunks([make_chunk(CLAUSE + " Again.", 1)])
    assert loaded == ["BAAI/bge-small-en-v1.5"]          # loaded once


# ---------- Settings from .env ----------

@pytest.fixture
def env(monkeypatch, tmp_path):
    for var in ENV_NAMES.values():
        monkeypatch.delenv(var, raising=False)
    yield tmp_path / ".env"
    for var in ENV_NAMES.values():
        os.environ.pop(var, None)


def test_from_env_defaults(env):
    assert EmbedConfig.from_env(env) == EmbedConfig()


def test_from_env_reads_the_file(env):
    env.write_text("EMBED_MODEL=BAAI/bge-base-en-v1.5\nEMBED_BATCH_SIZE=8\nEMBED_DEVICE=cuda\n"
                   "EMBED_CONTEXT_PREFIX=false\nEMBED_CACHE_DIR=.cache/vec\n")
    cfg = EmbedConfig.from_env(env)
    assert (cfg.model_name, cfg.batch_size, cfg.device, cfg.context_prefix) == (
        "BAAI/bge-base-en-v1.5", 8, "cuda", False)
    assert str(cfg.cache_dir).replace("\\", "/") == ".cache/vec"


def test_environment_variable_wins(env, monkeypatch):
    env.write_text("EMBED_BATCH_SIZE=8\n")
    monkeypatch.setenv("EMBED_BATCH_SIZE", "16")
    assert EmbedConfig.from_env(env).batch_size == 16


@pytest.mark.parametrize(("line", "message"), [
    ("EMBED_BATCH_SIZE=many", "EMBED_BATCH_SIZE must be a whole number"),
    ("EMBED_BATCH_SIZE=0", "batch_size must be 1 or more"),
    ("EMBED_CONTEXT_PREFIX=perhaps", "EMBED_CONTEXT_PREFIX must be true or false"),
])
def test_bad_values_are_refused(env, line, message):
    env.write_text(line + "\n")
    with pytest.raises(ValueError, match=message):
        EmbedConfig.from_env(env)


def test_project_env_is_valid(env, monkeypatch):
    """The project's own .env loads without errors (its values may differ from the defaults)."""
    from pathlib import Path
    project_env = Path(__file__).resolve().parents[2] / ".env"
    if not project_env.is_file():
        pytest.skip("no .env in the project root")
    monkeypatch.setattr(os, "environ", dict(os.environ))   # values from .env stay in this test
    EmbedConfig.from_env(project_env)


def test_huggingface_telemetry_is_off():
    import contract_review  # noqa: F401
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


# ---------- The real model (opt-in) ----------

@pytest.mark.skipif(not os.environ.get("RUN_EMBED"), reason="downloads bge-small: RUN_EMBED=1")
def test_real_model_finds_the_similar_clause():
    e = Embedder(EmbedConfig())
    assert e.dimension == 384
    draft, similar, unrelated = e.embed_chunks([
        make_chunk("P1 incidents shall be responded to within 2 hours.", 0),
        make_chunk("The Supplier responds to critical (P1) tickets within one hour.", 1),
        make_chunk("Packaging shall be recyclable and free of PVC.", 2,
                   path=["5 Sustainability Terms", "5.2 Packaging"]),
    ])

    def cos(a, b):
        return sum(x * y for x, y in zip(a.vector, b.vector, strict=True))
    assert cos(draft, similar) > cos(draft, unrelated) + 0.1
