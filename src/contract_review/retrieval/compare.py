"""compare.py - AI comparison of each draft clause with its knowledge-base passages.

    retrieve.py finds the passages (with scores)  ->  compare.py asks the AI model what they
    say about the clause  ->  every answer is CHECKED by code  ->  review.py puts it in the report

The model is LLM_MODEL in .env. Its name decides the provider: "gpt-..." uses the OpenAI API
(OPENAI_API_KEY), "claude-..." the Anthropic API (ANTHROPIC_API_KEY). Both return the same
structured answer, so everything after the call is identical.

Why an LLM here: similarity search finds passages about the same subject, but cannot see
that "within one hour" and "within two hours" differ. The model reads the clause next to its
passages and says whether they are consistent, where they deviate, or that the subject is
not covered - with exact quotes.

Why code checks the answer: an LLM can misquote or claim something the passages do not say.
  - every quote must appear in the passage it names (case and spacing ignored)
  - passage numbers must exist
  - "consistent" / "deviates" needs at least one verified quote, otherwise the clause is
    marked "could not be checked - review manually"
  - refusals, cut-off answers and API errors -> "not available" for that clause only
Clauses without any passage are "not covered" without calling the API.

One call per CLAUSE: the parts of one clause (paragraphs, list items, table rows of 2.1) go to
the model together - the clause's passages numbered once, each part with the passages found
for it - and the model answers every part separately. Fewer calls than one per part, with the
clause's context; the answers are checked per part exactly as before. A clause that fails as
a whole (API error, cut off twice, a part left out) falls back to one call per part.

Privacy: with this step on, the draft's clauses and their passages are sent to the provider's
API. OpenAI calls are made with store=False (the response is not kept for later retrieval).

Settings (.env): LLM_MODEL (the overview), LLM_COMPARE_MODEL (the clause comparisons - empty =
LLM_MODEL), OPENAI_API_KEY or ANTHROPIC_API_KEY, LLM_MAX_TOKENS, LLM_WORKERS,
LLM_REASONING_EFFORT (OpenAI only: none, low, medium, high, xhigh; empty = model default).
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

__all__ = ["Assessment", "CallRecord", "ClauseComparer", "CompareError", "LLMConfig",
           "STATUS_TEXT", "api_name", "provider_for", "write_usage_csv"]

ENV_NAMES = {"model": "LLM_MODEL", "max_tokens": "LLM_MAX_TOKENS", "workers": "LLM_WORKERS",
             "reasoning_effort": "LLM_REASONING_EFFORT", "compare_model": "LLM_COMPARE_MODEL",
             "tidy_model": "LLM_TIDY_MODEL", "score_model": "LLM_SCORE_MODEL"}
MODEL_SETTINGS = ("model", "compare_model", "tidy_model", "score_model")
# USD per million tokens (input, output), to estimate the cost of a review. List prices at
# the time of writing - check the provider's pricing page before relying on them.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "gpt-6.2-astra": (8.0, 40.0),
          "gpt-6.2-sol": (2.0, 10.0)}
PROVIDERS = {"openai": ("OPENAI_API_KEY", "openai", "gpt"),
             "anthropic": ("ANTHROPIC_API_KEY", "anthropic", "claude")}
EFFORTS = ("none", "low", "medium", "high", "xhigh")
CUT_OFF = "the answer was cut off"     # the start of the problem text for a cut-off answer
RETRY_EFFORT = "low"                   # a cut-off answer is asked again with this effort


def provider_for(model: str) -> str:
    """'gpt-...' -> openai, 'claude-...' -> anthropic."""
    name = model.strip().lower()
    if name.startswith("gpt"):
        return "openai"
    if name.startswith("claude"):
        return "anthropic"
    raise ValueError(f"LLM_MODEL {model!r}: use an OpenAI 'gpt-...' or an Anthropic "
                     "'claude-...' model")


def api_name(model: str) -> str:
    """For the report: which company's API received the text."""
    try:
        return {"openai": "OpenAI", "anthropic": "Anthropic (Claude)"}[provider_for(model)]
    except ValueError:
        return "AI provider's"

STATUS_TEXT = {
    "consistent": "CONSISTENT with the knowledge base",
    "deviates": "DEVIATES from the knowledge base",
    "not_covered": "NOT COVERED by the knowledge base",
    "needs_manual_review": "COULD NOT BE CHECKED - review manually",
    "unavailable": "NOT AVAILABLE",
}


# ---------- Settings ----------

@dataclass(frozen=True)
class LLMConfig:
    model: str = "claude-opus-5-5"
    max_tokens: int = 8000          # includes the model's reasoning tokens
    workers: int = 4                # clauses compared at the same time
    reasoning_effort: str | None = None   # OpenAI only; None = the model's default
    compare_model: str | None = None     # clause comparisons; None = the same as model
    tidy_model: str | None = None        # final contract: tidying text (a small model will do)
    score_model: str | None = None       # final contract: confidence scores (small model)

    def __post_init__(self) -> None:
        for name in MODEL_SETTINGS:                   # refuses unknown model families
            if getattr(self, name) is not None:
                provider_for(getattr(self, name))
        if self.reasoning_effort is not None and self.reasoning_effort not in EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {', '.join(EFFORTS)}, got "
                             f"{self.reasoning_effort!r}")
        if self.max_tokens < 1000:
            raise ValueError(f"max_tokens must be 1000 or more, got {self.max_tokens}")
        if not 1 <= self.workers <= 16:
            raise ValueError(f"workers must be 1-16, got {self.workers}")

    def for_comparison(self) -> LLMConfig:
        """The settings for the clause comparisons: compare_model if set, else model."""
        from dataclasses import replace
        if self.compare_model in (None, self.model):
            return self
        return replace(self, model=self.compare_model, compare_model=None)

    def for_task(self, model: str | None) -> LLMConfig:
        """The same settings with another model (None: this one) - one per task."""
        from dataclasses import replace
        if model in (None, self.model):
            return self
        return replace(self, model=model, compare_model=None, tidy_model=None,
                       score_model=None)

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> LLMConfig:
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values: dict = {}
        for name, var in ENV_NAMES.items():
            raw = (os.environ.get(var) or "").strip()
            if not raw:
                continue
            if name in (*MODEL_SETTINGS, "reasoning_effort"):
                values[name] = raw.lower() if name == "reasoning_effort" else raw
            elif raw.isdigit():
                values[name] = int(raw)
            else:
                raise ValueError(f"{var} must be a whole number, got {raw!r}")
        return cls(**values)


class CompareError(RuntimeError):
    """The comparison step cannot start (no API key, SDK missing)."""


# ---------- Token usage per call ----------

@dataclass(frozen=True)
class CallRecord:
    started: datetime
    seconds: float
    model: str
    purpose: str                 # "clause comparison", "overview and suggestions"
    item: str                    # which clause part, or "all clauses"
    status: str                  # "ok" or why the call failed
    input_tokens: int
    cached_input_tokens: int     # part of input_tokens served from the provider's cache
    output_tokens: int
    reasoning_tokens: int        # part of output_tokens used for reasoning (OpenAI reports it)
    cost_usd: float | None       # estimate from list prices; None for an unpriced model
    effort: str = ""             # the reasoning effort sent ("" = the model's default)


USAGE_COLUMNS = ["call", "started", "seconds", "model", "reasoning_effort", "purpose", "item",
                 "status",
                 "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens",
                 "total_tokens", "estimated_cost_usd"]


def write_usage_csv(records: Iterable[CallRecord], path: str | Path) -> Path:
    """One row per API call in the order they started, then a TOTAL row. UTF-8 with BOM, so
    Excel opens it with the right characters."""
    import csv
    rows = sorted(records, key=lambda r: r.started)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(USAGE_COLUMNS)
        for i, r in enumerate(rows, start=1):
            w.writerow([i, r.started.isoformat(timespec="seconds"), f"{r.seconds:.2f}",
                        r.model, r.effort, r.purpose, r.item, r.status, r.input_tokens,
                        r.cached_input_tokens, r.output_tokens, r.reasoning_tokens,
                        r.input_tokens + r.output_tokens,
                        "" if r.cost_usd is None else f"{r.cost_usd:.6f}"])
        costs = [r.cost_usd for r in rows]
        w.writerow(["TOTAL", "", f"{sum(r.seconds for r in rows):.2f}", "", "", "",
                    f"{len(rows)} call(s)", f"{sum(r.status == 'ok' for r in rows)} ok",
                    sum(r.input_tokens for r in rows),
                    sum(r.cached_input_tokens for r in rows),
                    sum(r.output_tokens for r in rows), sum(r.reasoning_tokens for r in rows),
                    sum(r.input_tokens + r.output_tokens for r in rows),
                    "" if None in costs else f"{sum(costs):.6f}"])
    return path


def failure_report(records: Iterable[CallRecord]) -> list[str]:
    """Screen lines about failed AI calls ([] if all answered): how many, and the reasons,
    most frequent first. A call that never reached the model has no tokens, so a run whose
    calls all failed shows 0 calls and 0 tokens - these lines say why."""
    from collections import Counter
    rows = list(records)
    failed = [r for r in rows if r.status != "ok"]
    if not failed:
        return []
    lines = [f"{len(failed)} of {len(rows)} AI call(s) failed"
             + (" - NONE reached the model, the AI results are empty:" if len(failed) ==
                len(rows) else ":")]
    for reason, n in Counter(r.status for r in failed).most_common(3):
        lines.append(f"  {n} x {reason}")
    lines.append("  (status column of the usage CSV, one row per call)")
    return lines


# ---------- What the model must return (sent as a JSON schema) ----------

class Difference(BaseModel):
    topic: str = Field(description="What differs, in a few words, e.g. 'P1 response time'")
    draft_says: str = Field(description="What the draft clause says on this point")
    knowledge_base_says: str = Field(description="What the passage says on this point")
    passage: int = Field(description="Number of the passage this comes from")


class Quote(BaseModel):
    passage: int = Field(description="Number of the passage")
    quote: str = Field(description="Exact words copied from that passage, at most 30 words")


class ClaudeAnswer(BaseModel):
    """The structured answer for one clause (the name is historical: any provider)."""
    status: Literal["consistent", "deviates", "not_covered"]
    summary: str = Field(description="One or two plain sentences for a reader who is not a "
                                     "lawyer or engineer")
    differences: list[Difference] = Field(description="Concrete differences; empty if "
                                                      "consistent or not covered")
    evidence: list[Quote] = Field(description="Exact quotes supporting the answer")

    @field_validator("status", mode="before")
    @classmethod
    def _lowercase(cls, v):
        # Structured outputs do not guarantee the capitalisation of enum values.
        return v.strip().lower() if isinstance(v, str) else v


# ---------- What the report gets (after checking) ----------

class PartAnswer(ClaudeAnswer):
    part: int = Field(description="The number of the part this answer is for")


class ClauseAnswers(BaseModel):
    """The structured answer for all parts of one clause - one entry per part."""
    parts: list[PartAnswer] = Field(description="One answer per part, in the parts' order")


@dataclass(frozen=True)
class Assessment:
    status: str                         # a key of STATUS_TEXT
    summary: str
    differences: list[Difference] = field(default_factory=list)
    evidence: list[Quote] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)       # what the checks changed, and why
    model: str = ""

    @property
    def label(self) -> str:
        return STATUS_TEXT[self.status]


SYSTEM = """You help Vestas contract reviewers. You compare ONE clause from a draft contract \
with numbered passages found in Vestas' knowledge base (signed contracts, earlier versions, \
technical documents, review comments).

Use only the clause and the passages below - no outside knowledge, no assumptions.

status:
- "consistent": the passages cover the clause's subject and agree with it, including numbers, \
deadlines, limits and obligations.
- "deviates": the passages cover the same subject but differ in at least one concrete point \
(a number, deadline, limit, scope, obligation or condition). List every difference.
- "not_covered": none of the passages deals with what the clause requires.

summary: one or two plain sentences a non-expert understands. Name the documents in words \
(e.g. "the service terms"), not passage numbers.
evidence: copy exact words from the passages (at most 30 words each) that support your answer. \
Copy them character for character; never paraphrase inside a quote."""


CLAUSE_SYSTEM = SYSTEM.replace("You compare ONE clause",
                               "You compare the PARTS of ONE clause") + """

This clause has several PARTS (paragraphs, list items or table rows). Answer EVERY part \
separately, with its part number, in the parts' order. Each part lists the passages found \
for it: compare a part only with its own passages and cite only those. Use the other parts \
only as context (e.g. a table row's meaning within its clause)."""

CLAUSE_MAX_PARTS = 8                   # more parts than this: the clause is split


def _clause_prompt(group: list) -> tuple[str, list]:
    """(prompt, passages): the clause's passages numbered once; each part with its own."""
    passages, number = [], {}
    for m in group:
        for h in m.hits:
            cid = h.chunk.metadata.chunk_id
            if cid not in number:
                number[cid] = len(passages) + 1
                passages.append(h)
    lines = ["DRAFT CLAUSE", _clause_header(group[0].draft), ""]
    for i, m in enumerate(group, start=1):
        own = ", ".join(f"[{number[h.chunk.metadata.chunk_id]}]" for h in m.hits) or "none"
        kind = "table row" if m.draft.metadata.element_type.value == "table_row" else "text"
        lines += [f"PART {i} ({kind}; its passages: {own})", m.draft.text, ""]
    lines.append("PASSAGES FROM THE KNOWLEDGE BASE")
    for i, hit in enumerate(passages, start=1):
        lines += ["", f"[{i}] {_where(hit)}", hit.chunk.text]
    return "\n".join(lines), passages


def _where(hit) -> str:
    m = hit.chunk.metadata
    return ", ".join(x for x in [m.source_file, f"page {m.page_number}" if m.page_number else "",
                                 f"clause {m.clause_id}" if m.clause_id else "",
                                 m.doc_type.value.replace("_", " ")] if x)


def _own_numbers(answer: PartAnswer, match, passages: list) -> ClaudeAnswer:
    """The answer with the clause's passage numbers turned into the part's own (1 = its
    first passage). A passage that is not the part's own becomes 0: check() removes it."""
    own = {h.chunk.metadata.chunk_id: i for i, h in enumerate(match.hits, start=1)}

    def mine(n: int) -> int:
        if 1 <= n <= len(passages):
            return own.get(passages[n - 1].chunk.metadata.chunk_id, 0)
        return 0
    return ClaudeAnswer(
        status=answer.status, summary=answer.summary,
        differences=[d.model_copy(update={"passage": mine(d.passage)})
                     for d in answer.differences],
        evidence=[q.model_copy(update={"passage": mine(q.passage)}) for q in answer.evidence])


def clause_key(match) -> tuple:
    """Parts with the same clause number (or heading path) are one clause."""
    m = match.draft.metadata
    return ("id", m.clause_id) if m.clause_id else ("path", tuple(m.heading_path))


def clause_groups(matches: Iterable) -> list[list]:
    """The matches with passages, grouped by clause in the draft's order, at most
    CLAUSE_MAX_PARTS parts per group."""
    groups: dict[tuple, list] = {}
    for m in matches:
        if m.hits:
            groups.setdefault(clause_key(m), []).append(m)
    out = []
    for parts in groups.values():
        out += [parts[i:i + CLAUSE_MAX_PARTS] for i in range(0, len(parts), CLAUSE_MAX_PARTS)]
    return out


def _prompt(match) -> str:
    lines = ["DRAFT CLAUSE", _clause_header(match.draft), match.draft.text, "",
             "PASSAGES FROM THE KNOWLEDGE BASE"]
    for i, hit in enumerate(match.hits, start=1):
        lines += ["", f"[{i}] {_where(hit)}", hit.chunk.text]
    return "\n".join(lines)


def _clause_header(chunk) -> str:
    m = chunk.metadata
    path = " > ".join(m.heading_path)
    return f"({path})" if path else ""


# ---------- Checks ----------

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower()


def check(answer: ClaudeAnswer, match, model: str) -> Assessment:
    """Keep only what can be verified against the passages."""
    n = len(match.hits)
    passages = [_norm(h.chunk.text) for h in match.hits]
    notes: list[str] = []

    evidence = []
    for q in answer.evidence:
        if not 1 <= q.passage <= n:
            notes.append(f"quote from passage {q.passage} removed: there is no such passage")
        elif not q.quote.strip() or _norm(q.quote.strip(" \"'")) not in passages[q.passage - 1]:
            notes.append(f"quote removed: not found word for word in passage {q.passage}")
        else:
            evidence.append(q)
    differences = []
    for d in answer.differences:
        if 1 <= d.passage <= n:
            differences.append(d)
        else:
            notes.append(f"difference '{d.topic}' removed: passage {d.passage} does not exist")

    status = answer.status.lower()
    if status in ("consistent", "deviates") and not evidence:
        notes.append("the AI answer could not be checked against the passages")
        status = "needs_manual_review"
    if status == "deviates" and not differences:
        notes.append("the AI said the clause deviates but named no checkable difference")
        status = "needs_manual_review"
    return Assessment(status=status, summary=answer.summary.strip(), differences=differences,
                      evidence=evidence, notes=notes, model=model)


# ---------- Calling Claude ----------

class ClauseComparer:
    """Compares draft clauses with their passages through the OpenAI or the Anthropic API.

    client: pass a ready client (tests); normally one is created from the provider's API key.
    """

    def __init__(self, config: LLMConfig | None = None, *, client=None) -> None:
        self.config = config or LLMConfig()
        self.provider = provider_for(self.config.model)
        self._client = client or self._connect(self.provider)
        self._cache: dict[tuple, Assessment] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.call_log: list[CallRecord] = []            # one record per API call

    @staticmethod
    def _connect(provider: str):
        key, package, extra = PROVIDERS[provider]
        if not (os.environ.get(key) or "").strip():
            raise CompareError(f"{key} is not set: add it to .env (never commit .env) to "
                               "write the final report")
        try:
            module = __import__(package)
        except ImportError as exc:
            raise CompareError(f"the {package} package is not installed: "
                               f"pip install -e \".[{extra}]\"") from exc
        return module.OpenAI() if provider == "openai" else module.Anthropic()

    # --- public
    def assess(self, match) -> Assessment:
        if not match.hits:
            return Assessment("not_covered", "No related text was found in the knowledge base.",
                              model="(no AI call: nothing to compare)")
        key = (match.draft.text, tuple(h.chunk.metadata.chunk_id for h in match.hits))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        result = self._ask(match)
        with self._lock:
            self._cache[key] = result
        return result

    def assess_all(self, matches: Iterable) -> dict[str, Assessment]:
        """{draft chunk id: assessment}: one call per clause (several clauses at a time);
        parts without passages need no call."""
        matches = list(matches)
        out = {m.draft.metadata.chunk_id: self.assess(m) for m in matches if not m.hits}
        with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
            for result in pool.map(self.assess_clause, clause_groups(matches)):
                out.update(result)
        return {m.draft.metadata.chunk_id: out[m.draft.metadata.chunk_id] for m in matches}

    def assess_clause(self, group: list) -> dict[str, Assessment]:
        """All parts of one clause in one call; a part the answer leaves out - or the whole
        clause, if the call fails - is asked on its own."""
        unique = {m.draft.metadata.chunk_id: m for m in group}       # a part only once
        if len(unique) < len(group):
            return self.assess_clause(list(unique.values()))
        if len(group) == 1:
            return {group[0].draft.metadata.chunk_id: self.assess(group[0])}
        content, passages = _clause_prompt(group)
        m0 = group[0].draft.metadata
        title = m0.heading_path[-1] if m0.heading_path else "untitled"
        limit = max(self.config.max_tokens, 1200 * len(group) + 2000)   # answers per part
        answer, problem = self.ask(CLAUSE_SYSTEM, content, ClauseAnswers, max_tokens=limit,
                                   purpose="clause comparison",
                                   item=f"{title} ({len(group)} parts)")
        by_number = {}
        for a in (getattr(answer, "parts", None) or []):
            by_number.setdefault(a.part, a)
        out = {}
        for i, m in enumerate(group, start=1):
            cid = m.draft.metadata.chunk_id
            if i in by_number:
                result = check(_own_numbers(by_number[i], m, passages), m, self.config.model)
                key = (m.draft.text, tuple(h.chunk.metadata.chunk_id for h in m.hits))
                with self._lock:
                    self._cache[key] = result
                out[cid] = result
            else:                                    # left out, or the clause call failed
                out[cid] = self.assess(m)
        return out

    def calls_needed(self, matches: Iterable) -> int:
        """How many comparison calls assess_all makes (if none fails)."""
        return len(clause_groups(matches))

    @property
    def estimated_cost_usd(self) -> float | None:
        price = PRICES.get(self.config.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000

    def ask(self, system: str, content: str, output_format, *, max_tokens: int | None = None,
            purpose: str = "", item: str = "", reasoning_effort: str | None = None):
        """One structured call to the model: (parsed answer, None) or (None, why it failed).
        Shared by every step that uses the AI. Every call is recorded in call_log (purpose
        and item say what it was for).

        A cut-off answer - the hidden reasoning used up LLM_MAX_TOKENS before the answer was
        written - is asked once more with low reasoning effort (OpenAI), so the limit can
        stay where it is: the answers themselves are short."""
        effort = reasoning_effort or self.config.reasoning_effort
        parsed, problem = self._ask_once(system, content, output_format, max_tokens, purpose,
                                         item, effort)
        if problem and problem.startswith(CUT_OFF) and self._can_lower(effort):
            parsed, problem = self._ask_once(system, content, output_format, max_tokens,
                                             purpose, f"{item} (retry, {RETRY_EFFORT} effort)",
                                             RETRY_EFFORT)
        return parsed, problem

    def _can_lower(self, effort: str | None) -> bool:
        """Only OpenAI takes an effort; 'none' and 'low' cannot be lowered to low."""
        return self.provider == "openai" and effort not in ("none", RETRY_EFFORT)

    def _ask_once(self, system, content, output_format, max_tokens, purpose, item, effort):
        limit = max_tokens or self.config.max_tokens
        started, t0 = datetime.now(), time.perf_counter()
        if self.provider == "openai":
            parsed, problem, response = self._call_openai(system, content, output_format, limit,
                                                          effort)
        else:
            parsed, problem, response = self._call_anthropic(system, content, output_format,
                                                             limit)
        self._record(response, started, time.perf_counter() - t0, purpose, item, problem,
                     effort if self.provider == "openai" else "")
        return parsed, problem

    def _call_anthropic(self, system: str, content: str, output_format, limit: int):
        try:
            response = self._client.messages.parse(
                model=self.config.model, max_tokens=limit, system=system,
                messages=[{"role": "user", "content": content}], output_format=output_format)
        except Exception as exc:                        # network, rate limit, bad key ...
            return None, f"the API call failed ({type(exc).__name__}: {str(exc)[:150]})", None
        stop = getattr(response, "stop_reason", None)
        if stop == "refusal":
            return None, "the model declined to answer", response
        if stop == "max_tokens":
            return None, f"{CUT_OFF} (LLM_MAX_TOKENS reached)", response
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            return None, "the answer did not have the expected structure", response
        return parsed, None, response

    def _call_openai(self, system: str, content: str, output_format, limit: int,
                     effort: str | None = None):
        kwargs = {"model": self.config.model, "instructions": system,
                  "input": [{"role": "user", "content": content}],
                  "text_format": output_format, "max_output_tokens": limit,
                  "store": False}                       # confidential: do not keep the response
        effort = effort or self.config.reasoning_effort
        if effort:
            kwargs["reasoning"] = {"effort": effort}
        try:
            response = self._client.responses.parse(**kwargs)
        except Exception as exc:                        # network, rate limit, bad key ...
            return None, f"the API call failed ({type(exc).__name__}: {str(exc)[:150]})", None
        if getattr(response, "status", None) == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
            if reason == "max_output_tokens":
                return None, (f"{CUT_OFF}: its reasoning and answer reached LLM_MAX_TOKENS"
                              ), response
            return None, f"the answer was incomplete ({reason or 'no reason given'})", response
        for out in getattr(response, "output", None) or []:
            for part in getattr(out, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    return None, "the model declined to answer", response
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            return None, "the answer did not have the expected structure", response
        return parsed, None, response

    # --- internals
    def _ask(self, match) -> Assessment:
        m = match.draft.metadata
        kind = "table row" if m.element_type.value == "table_row" else "text"
        title = m.heading_path[-1] if m.heading_path else "untitled"
        start = " ".join(match.draft.text.split())[:80]
        answer, problem = self.ask(SYSTEM, _prompt(match), ClaudeAnswer,
                                   purpose="clause comparison",
                                   item=f"{title} ({kind}): {start}")
        if answer is None:
            return self._unavailable(problem)
        return check(answer, match, self.config.model)

    def _unavailable(self, reason: str) -> Assessment:
        return Assessment("unavailable", reason, model=self.config.model)

    def _record(self, response, started: datetime, seconds: float, purpose: str, item: str,
                problem: str | None, effort: str | None = "") -> None:
        usage = getattr(response, "usage", None) if response is not None else None

        def num(obj, *names):
            for n in names:
                v = getattr(obj, n, None) if obj is not None else None
                if isinstance(v, int):
                    return v
            return 0
        inp, out = num(usage, "input_tokens"), num(usage, "output_tokens")
        cached = num(getattr(usage, "input_tokens_details", None), "cached_tokens") or \
            num(usage, "cache_read_input_tokens")
        reasoning = num(getattr(usage, "output_tokens_details", None), "reasoning_tokens")
        price = PRICES.get(self.config.model)
        cost = (inp * price[0] + out * price[1]) / 1_000_000 if price else None
        with self._lock:
            if response is not None:
                self.calls += 1
                self.input_tokens += inp
                self.output_tokens += out
            self.call_log.append(CallRecord(
                started=started, seconds=seconds, model=self.config.model, purpose=purpose,
                item=item, status="ok" if problem is None else problem, input_tokens=inp,
                cached_input_tokens=cached, output_tokens=out, reasoning_tokens=reasoning,
                cost_usd=cost, effort=effort or ""))
