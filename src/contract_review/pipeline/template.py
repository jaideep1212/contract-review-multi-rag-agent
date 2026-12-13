"""template.py - the standard contract template: which numbered heading is which section.

Vestas' drafts follow one template that "clearly splits between topics" (the case): every part
of the draft belongs to a numbered top heading, and the number says what to do with it.

    1  Front Matter and Interpretive Principles   fixed   - copied into the final contract as
                                                            it is; not searched, not in the
                                                            workbook
    2  Legal Terms                                legal
    3  Manufacturing Terms                        manufacturing
    4  Service Terms                              service
    5  Sustainability Terms                       sustainability
    6  Schedules, Signatures, Drafting Basis      fixed

The mapping is a setting (TEMPLATE_SECTIONS), so a new template version needs no code change.

SECTION_ROUTING decides how sections 2-5 are filed:
    template    (default) by the heading number above - exact, nothing to guess, no
                classification: the draft is assumed to put every clause under its right
                main heading
    contextual  by meaning: the votes of the most similar knowledge-base passages
                (classify.py) - an option, e.g. for drafts off the template
Fixed sections are fixed in both modes.

A part without a heading number of its own (the parser lost a heading, e.g. OCR misread
it) is under the same main heading as the part before it, so it takes that part's place.
Text before the first numbered heading (preamble, parties) is front matter: fixed.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from contract_review.common.models import ClassificationMethod, Section

__all__ = ["FIXED", "TemplateConfig", "decisions", "split", "top_number"]

FIXED = "fixed"                         # copied as it is into the final contract
ROUTINGS = ("template", "contextual")
DEFAULT_SECTIONS = "1=fixed,2=legal,3=manufacturing,4=service,5=sustainability,6=fixed"
_NUMBER = re.compile(r"^\s*(\d+)(?:[.\s]|$)")


def _parse_sections(raw: str) -> dict[str, str]:
    out = {}
    for item in filter(None, (x.strip() for x in raw.split(","))):
        number, _, target = item.partition("=")
        number, target = number.strip(), target.strip().lower()
        if not number.isdigit() or not target:
            raise ValueError(f"TEMPLATE_SECTIONS: '{item}' is not 'number=section'")
        if target != FIXED:
            try:
                target = Section(target).value
            except ValueError as exc:
                raise ValueError(f"TEMPLATE_SECTIONS: unknown section '{target}' (use "
                                 f"{', '.join(s.value for s in Section)} or {FIXED})") from exc
        out[number] = target
    return out


@dataclass(frozen=True)
class TemplateConfig:
    routing: str = "template"
    sections: dict = field(default_factory=lambda: _parse_sections(DEFAULT_SECTIONS))

    def __post_init__(self) -> None:
        if self.routing not in ROUTINGS:
            raise ValueError(f"SECTION_ROUTING must be one of {', '.join(ROUTINGS)}, "
                             f"got '{self.routing}'")

    @property
    def fixed_numbers(self) -> list[str]:
        return sorted((n for n, t in self.sections.items() if t == FIXED), key=int)

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> TemplateConfig:
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        routing = (os.environ.get("SECTION_ROUTING") or "template").strip().lower()
        raw = (os.environ.get("TEMPLATE_SECTIONS") or "").strip()
        return cls(routing=routing, sections=_parse_sections(raw or DEFAULT_SECTIONS))

    def target(self, chunk) -> str | None:
        """'fixed', a section value, or None if the part has no known heading number."""
        return self.sections.get(top_number(chunk) or "")


def top_number(chunk) -> str | None:
    """The number of the template heading a part sits under: '4' for clause 4.2.1."""
    m = chunk.metadata
    if m.clause_id:
        head = m.clause_id.split(".")[0]
        if head.isdigit():
            return str(int(head))
    if m.heading_path:
        found = _NUMBER.match(m.heading_path[0])
        if found:
            return str(int(found.group(1)))
    return None


def split(embedded: list, config: TemplateConfig) -> tuple[list, list, list]:
    """(fixed parts, parts filed by the template, parts to file by meaning), each in document
    order (embedded must be in document order). Template-filed parts carry their section,
    the clause-number rule and confidence 1. By meaning only with SECTION_ROUTING=contextual.
    """
    fixed, routed, by_meaning = [], [], []
    # before the first numbered heading: front matter (if the template has fixed sections)
    current = FIXED if config.fixed_numbers else None
    for e in embedded:
        target = config.target(e.chunk)
        if target is None:
            target = current                # under the same main heading as the part before
        current = target
        if target == FIXED:
            fixed.append(e)
        elif target is not None and config.routing == "template":
            meta = e.chunk.metadata.model_copy(update={
                "section": Section(target),
                "classification_method": ClassificationMethod.CLAUSE_NUMBER_RULE,
                "classification_confidence": 1.0})
            routed.append(type(e)(e.chunk.model_copy(update={"metadata": meta}), e.vector,
                                  e.embedding_text))
        else:
            by_meaning.append(e)
    return fixed, routed, by_meaning


def decisions(routed: list) -> list:
    """One ClauseSection per clause filed by the template (the report shows them like the
    classifier's decisions, with confidence 1.00)."""
    from contract_review.pipeline.classify import ClauseSection, clause_key, clause_title
    groups: dict[tuple, list] = defaultdict(list)
    for e in routed:
        groups[clause_key(e.chunk)].append(e)
    out = []
    for key, items in groups.items():
        section = items[0].chunk.metadata.section
        out.append(ClauseSection(
            key=key, title=clause_title(items[0].chunk), section=section, best=section,
            confidence=1.0, shares={section: 1.0}, voters=0, unmatched=0.0,
            chunk_ids=[e.chunk.metadata.chunk_id for e in items],
            reason=f"main heading {top_number(items[0].chunk) or 'above it'} of the "
                   "contract template"))
    return out
