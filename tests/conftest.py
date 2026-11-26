"""Shared pytest setup.

Adds an opt-in dump of the chunks that tests create:
    pytest --dump-chunks                      -> logs/test_runs/chunks_<timestamp>.jsonl
    pytest --dump-chunks --dump-dir other/dir -> custom folder
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from contract_review.common.models import Chunk

DUMP_PATH_KEY = pytest.StashKey[Path]()

TEST_DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def contract_draft_pdf() -> Path:
    """Path to the sample contract; skips the test if the file isn't there (e.g. in CI)."""
    path = TEST_DATA / "drafts" / "contract_draft.pdf"
    if not path.exists():
        pytest.skip(f"sample contract not found: {path}")
    return path


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("chunk dump")
    group.addoption("--dump-chunks", action="store_true", default=False,
                    help="Write chunks created in tests to a JSONL file.")
    group.addoption("--dump-dir", default="logs/test_runs",
                    help="Folder for the chunk dump (default: logs/test_runs).")


class _ChunkStore:
    """Collects chunks across the whole test session."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, chunk: Chunk, test_id: str) -> None:
        self.records.append({
            "test": test_id,
            "chunk": chunk.model_dump(mode="json"),          # full nested model
            "vector_metadata": chunk.to_vector_metadata(),   # what the vector store receives
        })


@pytest.fixture(scope="session")
def _chunk_store(request: pytest.FixtureRequest):
    store = _ChunkStore()
    yield store
    # Runs once, after the last test: write the file if the flag is set.
    config = request.config
    if not config.getoption("--dump-chunks") or not store.records:
        return
    out_dir = Path(config.getoption("--dump-dir"))
    if not out_dir.is_absolute():
        out_dir = config.rootpath / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"chunks_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for record in store.records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    config.stash[DUMP_PATH_KEY] = out_file


@pytest.fixture
def dump_chunk(_chunk_store: _ChunkStore, request: pytest.FixtureRequest):
    """Call dump_chunk(chunk1, chunk2, ...) inside a test to record chunks."""
    def _dump(*chunks: Chunk) -> None:
        for chunk in chunks:
            _chunk_store.add(chunk, request.node.nodeid)
    return _dump


def pytest_terminal_summary(terminalreporter, exitstatus, config: pytest.Config) -> None:
    path = config.stash.get(DUMP_PATH_KEY, None)
    if path is not None:
        terminalreporter.write_sep("-", f"chunk dump written to {path}")