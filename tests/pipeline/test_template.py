"""pipeline/template.py: every draft part is filed by the main heading it sits under."""
import pytest

from contract_review.common.models import (
    Chunk,
    ChunkMetadata,
    ClassificationMethod,
    DocType,
    ElementType,
    Section,
)
from contract_review.pipeline.embed import EmbeddedChunk
from contract_review.pipeline.template import FIXED, TemplateConfig, decisions, split


def part(i, clause_id=None, heads=()):
    meta = ChunkMetadata(chunk_id=f"c{i}", doc_id="d", doc_type=DocType.CONTRACT_DRAFT,
                         source_file="d.pdf", chunk_index=i, element_type=ElementType.TEXT,
                         clause_id=clause_id, heading_path=list(heads), run_id="r",
                         content_hash=f"h{i}", section=Section.GENERAL,
                         classification_method=ClassificationMethod.DEFAULT_GENERAL,
                         classification_confidence=0.0)
    return EmbeddedChunk(chunk=Chunk(text=f"text {i}", metadata=meta), vector=[1.0],
                         embedding_text=f"text {i}")


def ids(items):
    return [e.chunk.metadata.chunk_id for e in items]


def test_parts_are_filed_by_their_main_heading_number():
    parts = [part(0, "1"), part(1, "2.1"), part(2, "3.4.1"), part(3, "4.2"), part(4, "5.1"),
             part(5, "6.2")]
    fixed, routed, by_meaning = split(parts, TemplateConfig())
    assert ids(fixed) == ["c0", "c5"] and by_meaning == []
    assert [e.chunk.metadata.section for e in routed] == [
        Section.LEGAL, Section.MANUFACTURING, Section.SERVICE, Section.SUSTAINABILITY]
    assert {e.chunk.metadata.classification_confidence for e in routed} == {1.0}


def test_number_from_the_heading_when_the_clause_id_is_missing():
    (_, routed, _) = split([part(0, None, ["4 Service Terms", "4.2 Levels"])], TemplateConfig())
    assert routed[0].chunk.metadata.section == Section.SERVICE


def test_a_part_without_number_belongs_to_the_heading_above_it():
    parts = [part(0, "4.1"), part(1), part(2, "5.1"), part(3), part(4, "6.1"), part(5)]
    fixed, routed, by_meaning = split(parts, TemplateConfig())
    assert by_meaning == []                                  # nothing classified
    sections = {e.chunk.metadata.chunk_id: e.chunk.metadata.section for e in routed}
    assert sections == {"c0": Section.SERVICE, "c1": Section.SERVICE,
                        "c2": Section.SUSTAINABILITY, "c3": Section.SUSTAINABILITY}
    assert ids(fixed) == ["c4", "c5"]                        # after 6: still section 6


def test_text_before_the_first_heading_is_front_matter():
    fixed, routed, _ = split([part(0), part(1, "2.1")], TemplateConfig())
    assert ids(fixed) == ["c0"] and ids(routed) == ["c1"]


def test_contextual_routing_classifies_sections_2_to_5_only():
    parts = [part(0, "1"), part(1, "2.1"), part(2), part(3, "6.2")]
    fixed, routed, by_meaning = split(parts, TemplateConfig(routing="contextual"))
    assert ids(fixed) == ["c0", "c3"] and routed == [] and ids(by_meaning) == ["c1", "c2"]


def test_decisions_have_confidence_one():
    _, routed, _ = split([part(0, "4.2"), part(1)], TemplateConfig())
    first, inherited = decisions(routed)
    assert first.section == inherited.section == Section.SERVICE
    assert first.confidence == inherited.confidence == 1.0
    assert first.reason == "main heading 4 of the contract template"
    assert inherited.reason == "main heading above it of the contract template"


def test_settings(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in ("SECTION_ROUTING", "TEMPLATE_SECTIONS"):
        os.environ.pop(var, None)
    env = tmp_path / "t.env"
    env.write_text("SECTION_ROUTING=contextual\nTEMPLATE_SECTIONS=1=fixed,2=service\n")
    c = TemplateConfig.from_env(env)
    assert c.routing == "contextual" and c.sections == {"1": FIXED, "2": "service"}
    with pytest.raises(ValueError, match="unknown section 'sales'"):
        TemplateConfig.from_env(_write(tmp_path, "TEMPLATE_SECTIONS=2=sales\n"))
    with pytest.raises(ValueError, match="SECTION_ROUTING"):
        TemplateConfig(routing="keywords")


def _write(tmp_path, text):
    import os
    for var in ("SECTION_ROUTING", "TEMPLATE_SECTIONS"):
        os.environ.pop(var, None)
    p = tmp_path / "u.env"
    p.write_text(text)
    return p
