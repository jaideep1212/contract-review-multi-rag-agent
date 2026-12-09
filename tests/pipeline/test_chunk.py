"""chunk.py: ParsedDocument -> chunks. Documents are built by hand (no files, no unstructured);
the last test chunks the sample contract end to end."""
import pytest

from contract_review.common.models import (
    ClassificationMethod as M,
)
from contract_review.common.models import (
    DocType,
    ElementType,
    ImageInfo,
    ParsedDocument,
    ParsedElement,
    Section,
    SourceInfo,
    TableData,
)
from contract_review.pipeline.chunk import ChunkConfig, chunk, new_run_id

SLA = TableData(header=["Severity", "Initial response"],
                rows=[["P1 Critical", "1 hour"], ["P2 High", "4 business hours"]],
                caption="Response targets")
SERVICE = ["4 Service Terms", "4.2 Service Levels; Reporting; Remedies"]


def element(text, order, *, kind=ElementType.TEXT, clause="4.2", path=SERVICE, page=8, **kw):
    return ParsedElement(text=text, element_type=kind, clause_id=clause, heading_path=path,
                         page_number=page, order=order, **kw)


def document(*elements, source=None, doc_id="doc1") -> ParsedDocument:
    return ParsedDocument(doc_id=doc_id, source_file="drafts/contract.pdf",
                          source=source or SourceInfo(doc_type=DocType.CONTRACT_DRAFT),
                          parser="unstructured", elements=list(elements))


PARAGRAPH = "The Supplier shall respond to P1 incidents within one hour of notification."


def only(chunks):
    (c,) = chunks
    return c


# ---------- Paragraphs ----------

def test_paragraph_is_one_chunk_with_full_metadata():
    c = only(chunk(document(element(PARAGRAPH, 0)), run_id="run1"))
    m = c.metadata
    assert c.text == PARAGRAPH
    assert (m.clause_id, m.parent_clause_id, m.heading_path, m.page_number) == (
        "4.2", "4", SERVICE, 8)
    assert (m.element_type, m.doc_type, m.chunk_index, m.run_id) == (
        ElementType.TEXT, DocType.CONTRACT_DRAFT, 0, "run1")


def test_long_text_split_at_sentences_with_overlap():
    sentences = [f"Obligation {i} applies to every delivery of Products." for i in range(60)]
    cfg = ChunkConfig(max_words=80, overlap_words=20)
    chunks = chunk(document(element(" ".join(sentences), 0)), run_id="r", config=cfg)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 80 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)                  # cut at sentence ends
    first_of_next = chunks[1].text.split(". ")[0] + "."
    assert first_of_next in chunks[0].text                              # overlap
    joined = " ".join(c.text for c in chunks)
    assert all(s in joined for s in sentences)                          # nothing lost


def test_one_endless_sentence_is_still_split():
    text = " ".join(["word"] * 650)
    chunks = chunk(document(element(text, 0)), run_id="r", config=ChunkConfig(max_words=300))
    assert [len(c.text.split()) for c in chunks] == [300, 300, 50]


def test_tiny_fragments_merged_into_previous_text():
    chunks = chunk(document(
        element("The Parties sign this Agreement by their authorised signatories.", 0,
                clause="6.2", path=["6 Schedules", "6.2 Execution"]),
        element("Name / Title / Date", 1, clause="6.2", path=["6 Schedules", "6.2 Execution"])),
        run_id="r")
    assert only(chunks).text.endswith("signatories.\nName / Title / Date")


def test_fragments_are_not_merged_across_clauses():
    chunks = chunk(document(element(PARAGRAPH, 0),
                            element("See Schedule 5.", 1, clause="4.3",
                                    path=["4 Service Terms", "4.3 Credits"])), run_id="r")
    assert len(chunks) == 2


# ---------- Tables: one chunk per row ----------

def test_table_rows_are_separate_chunks_with_caption():
    chunks = chunk(document(element(SLA.to_markdown(), 0, kind=ElementType.TABLE, table=SLA)),
                   run_id="r")
    rows = [c for c in chunks if c.metadata.element_type == ElementType.TABLE_ROW]
    assert [c.text for c in rows] == [
        "Response targets | Severity: P1 Critical; Initial response: 1 hour",
        "Response targets | Severity: P2 High; Initial response: 4 business hours"]
    assert all(c.metadata.clause_id == "4.2" and c.metadata.heading_path == SERVICE
               for c in rows)


def test_table_rows_keep_their_table_header_and_cells():
    other = TableData(header=["KPI", "Target"], rows=[["Availability", "97%"]])
    chunks = chunk(document(
        element(SLA.to_markdown(), 0, kind=ElementType.TABLE, table=SLA),
        element(PARAGRAPH, 1),
        element(other.to_markdown(), 2, kind=ElementType.TABLE, table=other)), run_id="r")
    rows = [c.metadata for c in chunks if c.metadata.element_type == ElementType.TABLE_ROW]
    assert [m.table_cells for m in rows] == [["P1 Critical", "1 hour"],
                                             ["P2 High", "4 business hours"],
                                             ["Availability", "97%"]]
    assert rows[0].table_header == ["Severity", "Initial response"]
    assert rows[0].table_key == rows[1].table_key != rows[2].table_key   # one key per table
    text = next(c.metadata for c in chunks if c.metadata.element_type == ElementType.TEXT)
    assert (text.table_key, text.table_header, text.table_cells) == (None, None, None)


def test_table_cells_survive_the_vector_store_payload():
    from contract_review.pipeline.vector_store import _chunk_from_payload
    c = next(c for c in chunk(document(element(SLA.to_markdown(), 0, kind=ElementType.TABLE,
                                               table=SLA)), run_id="r")
             if c.metadata.element_type == ElementType.TABLE_ROW)
    back = _chunk_from_payload({**c.to_vector_metadata(), "text": c.text})
    assert back.metadata.table_cells == ["P1 Critical", "1 hour"]
    assert back.metadata.table_header == ["Severity", "Initial response"]


def test_small_table_also_kept_whole_for_display():
    chunks = chunk(document(element(SLA.to_markdown(), 0, kind=ElementType.TABLE, table=SLA)),
                   run_id="r")
    whole = [c for c in chunks if c.metadata.element_type == ElementType.TABLE]
    assert only(whole).text.startswith("Response targets\n| Severity | Initial response |")


def test_large_table_is_only_stored_as_rows():
    big = TableData(header=["Part", "Description"],
                    rows=[[f"P{i}", "a long description " * 10] for i in range(30)])
    chunks = chunk(document(element(big.to_markdown(), 0, kind=ElementType.TABLE, table=big)),
                   run_id="r")
    assert {c.metadata.element_type for c in chunks} == {ElementType.TABLE_ROW}
    assert len(chunks) == 30


def test_whole_table_chunk_can_be_switched_off():
    chunks = chunk(document(element(SLA.to_markdown(), 0, kind=ElementType.TABLE, table=SLA)),
                   run_id="r", config=ChunkConfig(keep_whole_tables=False))
    assert {c.metadata.element_type for c in chunks} == {ElementType.TABLE_ROW}


def test_key_value_table_rows():
    kv = TableData(header=["Field", "Value"], rows=[["TERM", "36 months"]], key_value=True)
    chunks = chunk(document(element(kv.to_markdown(), 0, kind=ElementType.TABLE, table=kv)),
                   run_id="r")
    assert chunks[0].text == "TERM: 36 months"
    assert chunks[0].metadata.table_header is None          # no real header row
    assert chunks[0].metadata.table_cells == ["TERM", "36 months"]


# ---------- Images ----------

def test_image_is_one_chunk():
    info = ImageInfo(source="vector", caption="Figure 1 - Flow", labels=["Forecast", "Build"])
    c = only(chunk(document(element(info.as_text(), 0, kind=ElementType.IMAGE, image=info,
                                    clause="3.1", path=["3 Manufacturing Terms"])), run_id="r"))
    assert c.metadata.element_type == ElementType.IMAGE
    assert c.text == "Figure 1 - Flow\nDiagram labels: Forecast | Build"


# ---------- Sections ----------

def section_of(el, source=None):
    m = chunk(document(el, source=source), run_id="r")[0].metadata
    return m.section, m.classification_method, m.classification_confidence


def test_folder_decides_for_knowledge_base_files():
    # The heading says "Legal Terms", but the file sits in the service/ folder: folder wins.
    kb = SourceInfo(doc_type=DocType.SIGNED_CONTRACT, section_hint=Section.SERVICE)
    el = element(PARAGRAPH, 0, clause="2.1", path=["2 Legal Terms", "2.1 Definitions"])
    assert section_of(el, kb) == (Section.SERVICE, M.DOCUMENT_MAPPING, 1.0)


@pytest.mark.parametrize(("path", "section"), [
    (["2 Legal Terms", "2.3 Liability"], Section.LEGAL),
    (["3 Manufacturing Terms", "3.2 Quality Management"], Section.MANUFACTURING),
    (["4 Service Terms", "4.1 Commissioning"], Section.SERVICE),
    (["5 Sustainability Terms", "5.1 Emissions"], Section.SUSTAINABILITY),
])
def test_heading_words_decide_for_drafts(path, section):
    el = element(PARAGRAPH, 0, clause=path[-1].split()[0], path=path)
    assert section_of(el) == (section, M.HEADING_RULE, 1.0)


def test_top_heading_wins_over_sub_heading():
    # "Delivery" is a manufacturing word, but the clause sits under Service Terms.
    el = element(PARAGRAPH, 0, clause="4.1", path=["4 Service Terms", "4.1 Delivery of spares"])
    assert section_of(el)[0] == Section.SERVICE


def test_template_number_when_heading_has_no_known_word():
    el = element(PARAGRAPH, 0, clause="4.7", path=["4 Annex", "4.7 Misc"])
    assert section_of(el) == (Section.SERVICE, M.CLAUSE_NUMBER_RULE, 0.9)


def test_unknown_goes_to_general():
    el = element(PARAGRAPH, 0, clause=None, path=["Appendix"])
    assert section_of(el) == (Section.GENERAL, M.DEFAULT_GENERAL, 0.0)


def test_section_rules_are_configurable():
    cfg = ChunkConfig(clause_sections={"4": Section.SUSTAINABILITY})
    el = element(PARAGRAPH, 0, clause="4.7", path=["4 Annex"])
    m = chunk(document(el), run_id="r", config=cfg)[0].metadata
    assert m.section == Section.SUSTAINABILITY


# ---------- Config checks ----------

@pytest.mark.parametrize(("kwargs", "message"), [
    ({"max_words": 500}, "max_words must be 1-380"),
    ({"max_words": 100, "overlap_words": 100}, "overlap_words must be"),
    ({"max_words": 100, "min_words": 120}, "min_words must be"),
])
def test_impossible_chunk_config_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ChunkConfig(**kwargs)


# ---------- Sizes from .env ----------

@pytest.fixture
def env(monkeypatch, tmp_path):
    """No CHUNK_ variables before or after the test (load_dotenv writes to os.environ)."""
    import os

    from contract_review.pipeline.chunk import ENV_NAMES
    for var in ENV_NAMES.values():
        monkeypatch.delenv(var, raising=False)
    yield tmp_path / ".env"
    for var in [*ENV_NAMES.values(), "OTHER_TOOL"]:      # load_dotenv writes to os.environ
        os.environ.pop(var, None)


def test_from_env_without_file_uses_defaults(env):
    assert ChunkConfig.from_env(env) == ChunkConfig()


def test_from_env_reads_the_file(env):
    env.write_text("CHUNK_MAX_WORDS=200\nCHUNK_OVERLAP_WORDS=25\nCHUNK_MIN_WORDS=4\n"
                   "CHUNK_KEEP_WHOLE_TABLES=false\n")
    cfg = ChunkConfig.from_env(env)
    assert (cfg.max_words, cfg.overlap_words, cfg.min_words, cfg.keep_whole_tables) == (
        200, 25, 4, False)


def test_environment_variable_wins_over_file(env, monkeypatch):
    env.write_text("CHUNK_MAX_WORDS=200\n")
    monkeypatch.setenv("CHUNK_MAX_WORDS", "150")
    assert ChunkConfig.from_env(env).max_words == 150


def test_missing_or_blank_names_keep_defaults(env):
    env.write_text("CHUNK_MAX_WORDS=\nOTHER_TOOL=1\n")
    assert ChunkConfig.from_env(env) == ChunkConfig()


@pytest.mark.parametrize(("line", "message"), [
    ("CHUNK_MAX_WORDS=lots", "CHUNK_MAX_WORDS must be a whole number"),
    ("CHUNK_KEEP_WHOLE_TABLES=maybe", "CHUNK_KEEP_WHOLE_TABLES must be true or false"),
    ("CHUNK_MAX_WORDS=500", "max_words must be 1-380"),
    ("CHUNK_OVERLAP_WORDS=400", "overlap_words must be"),
])
def test_bad_values_in_env_are_refused(env, line, message):
    env.write_text(line + "\n")
    with pytest.raises(ValueError, match=message):
        ChunkConfig.from_env(env)


def test_project_env_is_valid(env, monkeypatch):
    """The project's own .env loads without errors (its values may differ from the defaults)."""
    import os
    from pathlib import Path
    project_env = Path(__file__).resolve().parents[2] / ".env"
    if not project_env.is_file():
        pytest.skip("no .env in the project root")
    monkeypatch.setattr(os, "environ", dict(os.environ))   # values from .env stay in this test
    ChunkConfig.from_env(project_env)


# ---------- IDs and document context ----------

def test_ids_are_stable_across_runs():
    doc = document(element(PARAGRAPH, 0),
                   element("Service credits apply when a response target is missed.", 1))
    first, again = chunk(doc, run_id="run1"), chunk(doc, run_id="run2")
    assert [c.metadata.chunk_id for c in first] == [c.metadata.chunk_id for c in again]
    assert [c.metadata.chunk_index for c in first] == [0, 1]


def test_changed_text_gets_a_new_id():
    a = chunk(document(element(PARAGRAPH, 0)), run_id="r")[0].metadata.chunk_id
    b = chunk(document(element(PARAGRAPH.replace("one hour", "two hours"), 0)),
              run_id="r")[0].metadata.chunk_id
    assert a != b


def test_contract_and_version_carried():
    prev = SourceInfo(doc_type=DocType.PREVIOUS_VERSION, contract_id="C-7", version=2)
    m = chunk(document(element(PARAGRAPH, 0), source=prev), run_id="r")[0].metadata
    assert (m.doc_type, m.contract_id, m.version) == (DocType.PREVIOUS_VERSION, "C-7", 2)


def test_vector_metadata_is_flat():
    flat = chunk(document(element(PARAGRAPH, 0)), run_id="r")[0].to_vector_metadata()
    assert flat["section"] == "service" and flat["element_type"] == "text"
    assert flat["heading_path"] == "4 Service Terms > 4.2 Service Levels; Reporting; Remedies"


def test_run_id_format():
    assert len(new_run_id()) == len("20261127T120000Z-abc123")


def test_empty_document_gives_no_chunks():
    assert chunk(document(), run_id="r") == []


# ---------- The sample contract end to end ----------

def test_contract_sections(contract_draft_pdf):
    pytest.importorskip("unstructured")
    from contract_review.pipeline.parse import ParseConfig, parse
    from contract_review.pipeline.parsers.backend import PartitionConfig
    doc = parse(contract_draft_pdf, SourceInfo(doc_type=DocType.CONTRACT_DRAFT),
                config=ParseConfig(partition=PartitionConfig(strategy="fast")))
    chunks = chunk(doc, run_id=new_run_id())
    expected = {"1": Section.GENERAL, "2": Section.LEGAL, "3": Section.MANUFACTURING,
                "4": Section.SERVICE, "5": Section.SUSTAINABILITY, "6": Section.GENERAL}
    for c in chunks:
        assert c.metadata.section == expected[c.metadata.clause_id.split(".")[0]]
    assert all(len(c.text.split()) <= ChunkConfig().max_words for c in chunks)
