"""ingestion/ingest.py: knowledge-base folders -> vector store.

A fake parser (each line of a file becomes a paragraph) and a fake embedding model replace
unstructured and bge-small; the vector store is a real local Qdrant in a temporary folder.
"""
import json
import re
import zlib
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("qdrant_client")

from contract_review.common.models import (  # noqa: E402
    DocType,
    ElementType,
    ParsedDocument,
    ParsedElement,
    Section,
    make_doc_id,
)
from contract_review.ingestion import ingest as ingest_module  # noqa: E402
from contract_review.ingestion.ingest import (  # noqa: E402
    ENV_NAMES,
    IngestConfig,
    Manifest,
    ManifestError,
    ingest,
    main,
    section_from_folder,
)
from contract_review.pipeline.embed import EmbedConfig, Embedder  # noqa: E402
from contract_review.pipeline.parse import ParseError  # noqa: E402
from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig  # noqa: E402

DIM = 32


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


parsed: list[tuple[str, object]] = []          # (file, SourceInfo) the fake parser was given


def fake_parse(path, source, *, root, config):
    rel = Path(path).relative_to(root).as_posix()
    parsed.append((rel, source))
    text = Path(path).read_text(encoding="utf-8")
    if text.startswith("BROKEN"):
        raise ParseError(f"{Path(path).name}: the file may be damaged")
    els = [ParsedElement(text=line, element_type=ElementType.TEXT, order=i,
                         heading_path=["4 Service Terms"], clause_id="4")
           for i, line in enumerate(x for x in text.splitlines() if x.strip())]
    return ParsedDocument(doc_id=make_doc_id(rel), source_file=rel, source=source,
                          parser="fake", elements=els, warnings=[])


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    parsed.clear()
    monkeypatch.setattr(ingest_module, "_parse", fake_parse)


@pytest.fixture
def kb(tmp_path) -> Path:
    root = tmp_path / "business_case_files"
    for folder, name, text in [
        ("legal", "signed_2021.pdf", "Liability is capped at the annual contract value."),
        ("Service", "manual.pdf", "Respond to P1 incidents within one hour.\n"
                                  "Spare parts are stocked for ten years."),
        ("sustainability", "policy.docx", "Packaging shall be free of PVC."),
        ("misc", "notes.txt", "General notes about the programme."),
    ]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_text(text, encoding="utf-8")
    (root / "legal" / "manifest.yaml").write_text(
        "files:\n  signed_2021.pdf: {doc_type: signed_contract, contract_id: C-2021-014}\n",
        encoding="utf-8")
    return root


@pytest.fixture
def env(tmp_path):
    embedder = Embedder(EmbedConfig(), model=BagOfWords())
    store = VectorStore(VectorStoreConfig(path=tmp_path / "qdrant", collection="kb"),
                        model_name=embedder.model_name, dimension=DIM)
    cfg = IngestConfig(asset_dir=tmp_path / "assets", ledger=tmp_path / "ledger.json")
    yield store, embedder, cfg
    store.close()


def run(kb, env, **kw):
    store, embedder, cfg = env
    return ingest(kb, store=store, embedder=embedder, config=cfg, **kw)


def source_of(name):
    return next(s for f, s in parsed if f.endswith(name))


# ---------- A first run ----------

def test_everything_is_ingested(kb, env):
    report = run(kb, env)
    store = env[0]
    assert report.ok and len(report.ingested) == 4
    assert store.count() == 5                                # 1 + 2 + 1 + 1 lines
    assert store.count(make_doc_id("Service/manual.pdf")) == 2


def test_folder_sets_the_section(kb, env):
    run(kb, env)
    assert source_of("signed_2021.pdf").section_hint == Section.LEGAL
    assert source_of("manual.pdf").section_hint == Section.SERVICE        # "Service" folder
    assert source_of("notes.txt").section_hint is None


def test_manifest_sets_type_and_contract(kb, env):
    run(kb, env)
    signed = source_of("signed_2021.pdf")
    assert (signed.doc_type, signed.contract_id) == (DocType.SIGNED_CONTRACT, "C-2021-014")
    assert source_of("manual.pdf").doc_type == DocType.TECHNICAL_DOC      # not mentioned


def test_report_lists_guesses(kb, env):
    report = run(kb, env)
    assert set(report.default_type) == {"Service/manual.pdf", "sustainability/policy.docx",
                                        "misc/notes.txt"}
    assert report.no_section == ["misc/notes.txt"]
    assert "not in a manifest" in report.summary()


def test_stored_chunks_carry_section_and_type(kb, env):
    run(kb, env)
    store = env[0]
    hits = store.search(env[1].embed_documents(["Liability is capped"])[0], k=1)
    m = hits[0].chunk.metadata
    assert (m.section, m.doc_type, m.contract_id) == (
        Section.LEGAL, DocType.SIGNED_CONTRACT, "C-2021-014")


# ---------- Incremental ----------

def test_unchanged_files_are_skipped(kb, env):
    run(kb, env)
    parsed.clear()
    report = run(kb, env)
    assert parsed == [] and len(report.unchanged) == 4 and report.ingested == []


def test_changed_file_is_replaced(kb, env):
    run(kb, env)
    (kb / "Service" / "manual.pdf").write_text("Respond to P1 incidents within two hours.",
                                               encoding="utf-8")
    report = run(kb, env)
    assert report.ingested == [("Service/manual.pdf", 1)]
    assert env[0].count(make_doc_id("Service/manual.pdf")) == 1          # old 2 chunks gone


def test_deleted_file_is_removed_from_the_store(kb, env):
    run(kb, env)
    (kb / "misc" / "notes.txt").unlink()
    report = run(kb, env)
    assert report.removed == ["misc/notes.txt"]
    assert env[0].count(make_doc_id("misc/notes.txt")) == 0
    assert "misc/notes.txt" not in json.loads(env[2].ledger.read_text()).popitem()[1]


def test_force_reingests_everything(kb, env):
    run(kb, env)
    parsed.clear()
    assert len(run(kb, env, force=True).ingested) == 4 and len(parsed) == 4


def test_store_emptied_by_hand_is_refilled(kb, env, tmp_path):
    run(kb, env)
    env[0].delete_document(make_doc_id("legal/signed_2021.pdf"))
    report = run(kb, env)
    assert report.ingested == [("legal/signed_2021.pdf", 1)]


# ---------- Failures and dry run ----------

def test_one_bad_file_does_not_stop_the_run(kb, env):
    (kb / "legal" / "broken.pdf").write_text("BROKEN", encoding="utf-8")
    report = run(kb, env)
    assert not report.ok
    assert report.failed == [("legal/broken.pdf", "broken.pdf: the file may be damaged")]
    assert len(report.ingested) == 4


def test_failed_file_is_retried_next_time(kb, env):
    bad = kb / "legal" / "broken.pdf"
    bad.write_text("BROKEN", encoding="utf-8")
    run(kb, env)
    bad.write_text("Now a readable clause about warranties.", encoding="utf-8")
    assert ("legal/broken.pdf", 1) in run(kb, env).ingested


def test_dry_run_changes_nothing(kb, env):
    report = run(kb, env, dry_run=True)
    assert report.dry_run and len(report.ingested) == 4 and "would ingest" in report.summary()
    assert env[0].count() == 0 and not env[2].ledger.exists() and parsed == []


def test_hidden_temporary_and_manifest_files_are_skipped(kb, env):
    (kb / "legal" / "~$signed_2021.docx").write_text("lock", encoding="utf-8")
    (kb / "legal" / ".hidden.pdf").write_text("x", encoding="utf-8")
    (kb / ".git").mkdir()
    (kb / ".git" / "config").write_text("x", encoding="utf-8")
    report = run(kb, env)
    assert sorted(f for f, _ in report.ingested) == [
        "Service/manual.pdf", "legal/signed_2021.pdf", "misc/notes.txt",
        "sustainability/policy.docx"]


def test_missing_root(tmp_path, env):
    with pytest.raises(FileNotFoundError, match="knowledge-base folder not found"):
        ingest(tmp_path / "nope", store=env[0], embedder=env[1], config=env[2])


# ---------- Manifest ----------

def manifest(tmp_path, text):
    (tmp_path / "manifest.yaml").write_text(text, encoding="utf-8")
    return Manifest.load(tmp_path)


def test_manifest_patterns_and_defaults(tmp_path):
    m = manifest(tmp_path, "defaults: {doc_type: technical_doc}\n"
                           "files:\n"
                           "  'review_*.eml': {doc_type: review_comment}\n"
                           "  northshore_v2.pdf: {doc_type: previous_version, "
                           "contract_id: C-7, version: 2}\n")
    assert m.entry_for("Review_4-2.eml") == (m.files["review_*.eml"], True)   # any case
    v2, mentioned = m.entry_for("northshore_v2.pdf")
    assert mentioned and (v2.doc_type, v2.contract_id, v2.version) == (
        DocType.PREVIOUS_VERSION, "C-7", 2)
    other, mentioned = m.entry_for("datasheet.pdf")
    assert not mentioned and other.doc_type == DocType.TECHNICAL_DOC


def test_manifest_section_overrides_folder(kb, env):
    (kb / "misc" / "manifest.yaml").write_text("section: manufacturing\n", encoding="utf-8")
    report = run(kb, env)
    assert source_of("notes.txt").section_hint == Section.MANUFACTURING
    assert report.no_section == []


def test_no_manifest_means_defaults(tmp_path):
    assert Manifest.load(tmp_path) == Manifest()


@pytest.mark.parametrize(("text", "message"), [
    ("files:\n  a.pdf: {doc_type: contract_draft}\n", "drafts are never stored"),
    ("files:\n  a.pdf: {doc_typ: signed_contract}\n", "doc_typ"),          # typo
    ("section: finance\n", "section"),                                     # not a section
    ("files: [a, b\n", "manifest.yaml"),                                   # broken YAML
])
def test_bad_manifest_is_refused(tmp_path, text, message):
    with pytest.raises(ManifestError, match=message):
        manifest(tmp_path, text)


def test_bad_manifest_fails_only_its_folder(kb, env):
    (kb / "misc" / "manifest.yaml").write_text("section: finance\n", encoding="utf-8")
    report = run(kb, env)
    assert [f for f, _ in report.failed] == ["misc/notes.txt"]
    assert len(report.ingested) == 3


def test_previous_version_without_version_is_reported(kb, env):
    (kb / "legal" / "manifest.yaml").write_text(
        "files:\n  signed_2021.pdf: {doc_type: previous_version}\n", encoding="utf-8")
    report = run(kb, env)
    assert report.failed and "version" in report.failed[0][1]


@pytest.mark.parametrize(("parts", "section"), [
    (("legal", "a.pdf"), Section.LEGAL), (("MANUFACTURING", "x", "a.pdf"),
                                          Section.MANUFACTURING),
    (("misc", "a.pdf"), None), (("a.pdf",), None),
])
def test_section_from_folder(parts, section):
    assert section_from_folder(Path(*parts)) == section


# ---------- Settings and command line ----------

@pytest.fixture
def env_vars(monkeypatch):
    import os
    for var in ENV_NAMES.values():
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(os, "environ", dict(os.environ))


def test_from_env(env_vars, tmp_path):
    f = tmp_path / ".env"
    f.write_text("KB_ROOT=C:/Vestas/business_case_files\nKB_ASSET_DIR=data/assets\n")
    cfg = IngestConfig.from_env(f)
    assert cfg.root == Path("C:/Vestas/business_case_files")
    assert cfg.asset_dir == Path("data/assets") and cfg.ledger == IngestConfig().ledger


def test_command_line(kb, tmp_path, monkeypatch, env_vars, capsys):
    from contract_review.pipeline import embed as embed_module
    monkeypatch.setattr(embed_module.Embedder, "_model", lambda self: BagOfWords())
    settings = tmp_path / "test.env"
    settings.write_text(f"VECTOR_STORE_PATH={tmp_path / 'cli_qdrant'}\n"
                        f"KB_LEDGER={tmp_path / 'cli_ledger.json'}\n"
                        f"KB_ASSET_DIR={tmp_path / 'cli_assets'}\n"
                        f"EMBED_CACHE_DIR={tmp_path / 'cli_cache'}\n")
    assert main([str(kb), "--env-file", str(settings)]) == 0
    out = capsys.readouterr().out
    assert "ingested: 4 file(s), 5 chunk(s)" in out and "holds 5 chunk(s)" in out
    (kb / "legal" / "broken.pdf").write_text("BROKEN", encoding="utf-8")
    assert main([str(kb), "--env-file", str(settings)]) == 1           # failures -> exit 1
