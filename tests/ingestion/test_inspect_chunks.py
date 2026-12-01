"""ingestion/inspect_chunks.py: list stored chunks per section (real Qdrant in a temp folder)."""
import csv
import os

import pytest

pytest.importorskip("qdrant_client")

from contract_review.common.models import Chunk as ChunkModel  # noqa: E402
from contract_review.common.models import (  # noqa: E402
    ClassificationMethod,
    DocType,
    ElementType,
    Section,
)
from contract_review.ingestion.inspect_chunks import main  # noqa: E402
from contract_review.pipeline.embed import EmbeddedChunk  # noqa: E402
from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig  # noqa: E402


def item(text, source, index, section, method, confidence, *, clause=None, path=()):
    chunk = ChunkModel.create(
        text, doc_id=source, chunk_index=index, source_file=source,
        doc_type=DocType.TECHNICAL_DOC, section=section, classification_method=method,
        classification_confidence=confidence, clause_id=clause, heading_path=list(path),
        element_type=ElementType.TEXT, page_number=2, run_id="r")
    vector = [1.0, float(index), 0.0, 0.0]
    n = sum(x * x for x in vector) ** 0.5
    return EmbeddedChunk(chunk, [x / n for x in vector], text)


GENERAL = ClassificationMethod.DEFAULT_GENERAL
CHUNKS = [
    item("Notices must be sent in writing to the addresses above.", "Misc/terms.pdf", 1,
         Section.GENERAL, GENERAL, 0.0, clause="9.1", path=["9 Miscellaneous", "9.1 Notices"]),
    item("This agreement is governed by Danish law.", "Misc/terms.pdf", 0, Section.GENERAL,
         GENERAL, 0.0),
    item("The Supplier shall respond within one hour.", "Service terms/sla.pdf", 0,
         Section.SERVICE, ClassificationMethod.DOCUMENT_MAPPING, 1.0),
    item("Liability is capped.", "Other/x.pdf", 0, Section.LEGAL,
         ClassificationMethod.HEADING_RULE, 1.0, path=["Liability"]),
]


@pytest.fixture
def settings(tmp_path):
    for var in ("VECTOR_STORE_PATH", "VECTOR_COLLECTION", "VECTOR_STORE_URL"):
        os.environ.pop(var, None)
    store_path = tmp_path / "q"
    with VectorStore(VectorStoreConfig(path=store_path), model_name="m", dimension=4) as s:
        s.replace_documents(CHUNKS)
    env = tmp_path / "test.env"
    env.write_text(f"VECTOR_STORE_PATH={store_path}\n")
    yield env
    for var in ("VECTOR_STORE_PATH",):
        os.environ.pop(var, None)


def run(settings, tmp_path, *extra):
    out = tmp_path / "out"
    code = main(["--env-file", str(settings), "--out-dir", str(out), *extra])
    files = sorted(out.glob("*")) if out.exists() else []
    return code, files


def test_general_by_default_in_document_order(settings, tmp_path, capsys):
    code, (text_file,) = run(settings, tmp_path)
    assert code == 0 and text_file.name.startswith("chunks_general_")
    text = text_file.read_text(encoding="utf-8")
    assert "2 chunk(s) in section 'general' from 1 file(s)." in text
    assert text.index("governed by Danish law") < text.index("Notices must be sent")
    assert "Misc/terms.pdf  (2 chunk(s))" in text
    assert "Section: no rule applied, so general (default_general, confidence 0.00)" in text
    assert "Headings: 9 Miscellaneous > 9.1 Notices" in text
    assert "#1 | general | text | page 2 | clause 9.1" in text
    assert "respond within one hour" not in text
    assert "Chunks:" in capsys.readouterr().out


def test_overview_counts_every_section(settings, tmp_path, capsys):
    run(settings, tmp_path)
    screen = capsys.readouterr().out
    assert "general" in screen and "2 default_general" in screen
    assert "1 document_mapping" in screen and "1 heading_rule" in screen
    total = next(line for line in screen.splitlines() if line.startswith("total"))
    assert total.split() == ["total", "4", "3"]


def test_other_section_and_all(settings, tmp_path):
    _, (legal,) = run(settings, tmp_path, "--section", "legal")
    assert "Liability is capped." in legal.read_text(encoding="utf-8")
    _, files = run(settings, tmp_path, "--section", "all")
    every = next(f for f in files if "chunks_all_" in f.name).read_text(encoding="utf-8")
    assert "4 chunk(s) in section 'all'" in every


def test_file_filter(settings, tmp_path):
    _, (f,) = run(settings, tmp_path, "--section", "all", "--file", "service TERMS")
    text = f.read_text(encoding="utf-8")
    assert "respond within one hour" in text and "Danish law" not in text


def test_csv_for_marking_up(settings, tmp_path):
    _, files = run(settings, tmp_path, "--csv")
    sheet = next(f for f in files if f.suffix == ".csv")
    rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
    assert [r["chunk_index"] for r in rows] == ["0", "1"]
    assert rows[1]["headings"] == "9 Miscellaneous > 9.1 Notices"
    assert rows[1]["decided_by"] == "default_general" and rows[1]["correct_section"] == ""


def test_empty_section_says_none(settings, tmp_path):
    _, (f,) = run(settings, tmp_path, "--section", "sustainability")
    assert "\nNone.\n" in f.read_text(encoding="utf-8")


def test_nothing_ingested_is_explained(tmp_path, capsys):
    os.environ.pop("VECTOR_STORE_PATH", None)
    env = tmp_path / "e.env"
    env.write_text(f"VECTOR_STORE_PATH={tmp_path / 'none'}\n")
    assert main(["--env-file", str(env), "--out-dir", str(tmp_path / "o")]) == 1
    assert "run the ingestion first" in capsys.readouterr().err
    assert not (tmp_path / "none").exists()
    os.environ.pop("VECTOR_STORE_PATH", None)
