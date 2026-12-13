"""Shared pytest setup.

Fixtures:
    contract_draft_pdf -> the sample contract (tests/data/drafts/contract_draft.pdf)
    samples            -> folder of generated sample files (Word, Excel, PowerPoint, HTML,
                          e-mail) for the parser tests; skipped if the format libraries
                          (installed with unstructured[all-docs]) are missing

Opt-in tests (slow, downloading or paid) are marked @pytest.mark.opt_in("RUN_..."). They run
only when that flag is 1 in the project's .env - not from environment variables:
    RUN_HIRES=1   hi_res parsing of the sample contract (slow)
    RUN_EMBED=1   the real bge-small model (downloads it once)
    RUN_LLM=1     one real call to LLM_MODEL (costs a little; needs its API key in .env)

Adds an opt-in dump of the chunks that tests create:
    pytest --dump-chunks                      -> logs/test_runs/chunks_<timestamp>.jsonl
    pytest --dump-chunks --dump-dir other/dir -> custom folder
"""
from __future__ import annotations

import json
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import pytest

from contract_review.common.models import Chunk

DUMP_PATH_KEY = pytest.StashKey[Path]()

TEST_DATA = Path(__file__).parent / "data"
PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"
OPT_IN_FLAGS = ("RUN_HIRES", "RUN_EMBED", "RUN_LLM")


def env_flag(name: str) -> bool:
    """A flag from the project's .env file: 1 / true / yes = on; missing or 0 = off."""
    if not PROJECT_ENV.exists():
        return False
    from dotenv import dotenv_values
    value = (dotenv_values(PROJECT_ENV).get(name) or "").strip().lower()
    return value in ("1", "true", "yes")


@pytest.fixture(autouse=True)
def _draft_store_in_tmp(tmp_path, monkeypatch):
    """A review stores the draft's vectors (DRAFT_STORE_PATH): never in the project folder
    during tests. A test's own settings file can still choose a folder after popping it."""
    monkeypatch.setenv("DRAFT_STORE_PATH", str(tmp_path / "draft_store"))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "opt_in(flag, reason): run only when the flag is 1 in "
                                       ".env (RUN_HIRES, RUN_EMBED, RUN_LLM)")


def pytest_runtest_setup(item: pytest.Item) -> None:
    marker = item.get_closest_marker("opt_in")
    if marker is None:
        return
    flag = marker.args[0]
    if flag not in OPT_IN_FLAGS:
        raise ValueError(f"unknown opt-in flag {flag!r}: use one of {', '.join(OPT_IN_FLAGS)}")
    if not env_flag(flag):
        reason = marker.kwargs.get("reason", "opt-in")
        pytest.skip(f"{reason}: set {flag}=1 in .env to run")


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


# ---------- Sample files for the parser tests ----------

@pytest.fixture(scope="session")
def samples(tmp_path_factory) -> Path:
    from datetime import date

    # Installed with unstructured[all-docs]. Missing -> skip the tests that need samples.
    docx = pytest.importorskip("docx", reason="python-docx not installed: "
                               'pip install "unstructured[all-docs]>=0.27,<0.28"')
    openpyxl = pytest.importorskip("openpyxl", reason="openpyxl not installed")
    pptx = pytest.importorskip("pptx", reason="python-pptx not installed")
    from pptx.util import Inches
    Document, Workbook, Presentation = docx.Document, openpyxl.Workbook, pptx.Presentation

    d = tmp_path_factory.mktemp("samples")

    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "CONFIDENTIAL header"
    doc.add_heading("1 General", 1)
    doc.add_paragraph("This document lists spare-part commitments.")
    doc.add_heading("1.1 Spare parts", 2)
    doc.add_paragraph("Table 1 - Spare part stock", style="Caption")
    t = doc.add_table(rows=4, cols=3)
    t.cell(0, 0).text = "Part"
    t.cell(0, 1).merge(t.cell(0, 2)).text = "Stock"
    t.cell(1, 1).text, t.cell(1, 2).text = "Min", "Max"
    t.cell(0, 0).merge(t.cell(1, 0))
    for r, row in enumerate([("Gearbox", "2", "4"), ("Blade bearing", "1", "3")], 2):
        for c, value in enumerate(row):
            t.cell(r, c).text = value
    doc.add_paragraph("Stock is reviewed quarterly.", style="List Bullet")
    doc.add_paragraph("Shortfalls are reported within 5 days.", style="List Bullet")
    doc.save(d / "spares.docx")

    wb = Workbook()
    ws = wb.active
    ws.title = "KPIs"
    ws["A1"] = "Service KPI targets"
    ws.append(["KPI", "Target", "Since"])
    ws.append(["Availability", 0.97, date(2025, 1, 1)])
    ws["B3"].number_format = "0%"
    ws.append([])
    ws.append(["Region", "Technicians"])
    ws.append(["North", 12])
    wb.save(d / "kpis.xlsx")

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Service performance"
    table = slide.shapes.add_table(2, 2, Inches(.5), Inches(2), Inches(6), Inches(1)).table
    for r, (a, b) in enumerate([("Region", "Availability"), ("North", "97.5%")]):
        table.cell(r, 0).text, table.cell(r, 1).text = a, b
    slide.notes_slide.notes_text_frame.text = "Mention the P1 response time."
    prs.save(d / "deck.pptx")

    (d / "sla.html").write_text(
        "<html><body><nav>Home | About</nav><h2>4.2 Service Levels</h2>"
        "<p>Targets per severity:</p><table>"
        '<tr><th rowspan="2">Severity</th><th colspan="2">Targets</th></tr>'
        "<tr><th>Response</th><th>Resolution</th></tr>"
        "<tr><td>P1</td><td>1 hour</td><td>5 days</td></tr></table></body></html>",
        encoding="utf-8")

    msg = EmailMessage()
    msg["Subject"] = "Review comments on clause 4.2"
    msg["From"] = "legal@example.com"
    msg["To"] = "contracts@example.com"
    msg.set_content("plain")
    msg.add_alternative("<p>Clause 4.2 is too aggressive:</p><table><tr><th>Severity</th>"
                        "<th>Proposed</th></tr><tr><td>P1</td><td>2 hours</td></tr></table>",
                        subtype="html")
    msg.add_attachment(b"Part,Lead time\nGearbox,12 weeks\n", maintype="text", subtype="csv",
                       filename="lead_times.csv")
    (d / "comments.eml").write_bytes(bytes(msg))
    return d
