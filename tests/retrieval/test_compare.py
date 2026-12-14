"""retrieval/compare.py: Claude compares a clause with its passages; code checks the answer.

A fake client returns prepared answers, so no API key, network or cost is involved.
The real API test is opt-in: RUN_LLM=1 in .env, plus the API key of LLM_MODEL.
"""
import os
from types import SimpleNamespace

import pytest

from contract_review.common.models import Chunk as ChunkModel
from contract_review.common.models import (
    ClassificationMethod,
    DocType,
    ElementType,
    Section,
)
from contract_review.pipeline.retrieve import ClauseMatches
from contract_review.pipeline.vector_store import SearchHit
from contract_review.retrieval.compare import (
    ENV_NAMES,
    SYSTEM,
    Assessment,
    ClaudeAnswer,
    ClauseComparer,
    CompareError,
    Difference,
    LLMConfig,
    Quote,
    check,
)

SERVICE = ["4 Service Terms", "4.2 Service Levels"]


def chunk(text, index=0, doc_type=DocType.TECHNICAL_DOC, source="Service terms/terms.pdf"):
    return ChunkModel.create(
        text, doc_id=source, chunk_index=index, source_file=source, doc_type=doc_type,
        section=Section.SERVICE, classification_method=ClassificationMethod.DOCUMENT_MAPPING,
        classification_confidence=1.0, clause_id="4.2", heading_path=SERVICE,
        element_type=ElementType.TEXT, page_number=4, run_id="r")


DRAFT = chunk("The Supplier shall respond to P1 incidents within two hours.",
              doc_type=DocType.CONTRACT_DRAFT, source="draft.pdf")
P1 = chunk("The Supplier shall respond to P1 incidents within one hour of notification.", 1)
CREDITS = chunk("Service credits are capped at 10 % of the monthly fee.", 2)
MATCH = ClauseMatches(DRAFT, [SearchHit(P1, 0.92), SearchHit(CREDITS, 0.61)])


def answer(status="deviates", **kw):
    data = {"status": status, "summary": "The draft allows two hours; the terms require one.",
            "differences": [Difference(topic="P1 response time", draft_says="two hours",
                                       knowledge_base_says="one hour", passage=1)],
            "evidence": [Quote(passage=1, quote="respond to P1 incidents within one hour")]}
    data.update(kw)
    return ClaudeAnswer(**data)


class FakeClient:
    """Mimics anthropic.Anthropic().messages.parse(...)."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def parse(self, **kw):
        self.requests.append(kw)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r


def reply(parsed=None, stop="end_turn", tokens=(1200, 300)):
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


def comparer(*responses, **config):
    return ClauseComparer(LLMConfig(**config), client=FakeClient(*responses))


# ---------- What is sent ----------

def test_request_contains_clause_numbered_passages_and_schema():
    c = comparer(reply(answer()))
    c.assess(MATCH)
    req = c._client.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["output_format"] is ClaudeAnswer
    assert req["system"] == SYSTEM
    text = req["messages"][0]["content"]
    assert "DRAFT CLAUSE\n(4 Service Terms > 4.2 Service Levels)\nThe Supplier shall respond" \
        in text
    assert "[1] Service terms/terms.pdf, page 4, clause 4.2, technical doc\nThe Supplier" in text
    assert "[2] " in text and "Service credits are capped" in text


def test_instructions_forbid_outside_knowledge_and_paraphrased_quotes():
    assert "no outside knowledge" in SYSTEM and "never paraphrase inside a quote" in SYSTEM


# ---------- Checking the answer ----------

def test_checked_deviation_is_kept():
    a = comparer(reply(answer())).assess(MATCH)
    assert a.status == "deviates" and a.label == "DEVIATES from the knowledge base"
    assert a.differences[0].topic == "P1 response time" and a.notes == []


def test_quote_must_appear_in_its_passage():
    bad = answer(status="consistent", differences=[],
                 evidence=[Quote(passage=1, quote="respond within thirty minutes")])
    a = check(bad, MATCH, "m")
    assert a.status == "needs_manual_review" and a.evidence == []
    assert "not found word for word in passage 1" in a.notes[0]


def test_quote_from_the_wrong_passage_is_removed():
    a = check(answer(evidence=[Quote(passage=2, quote="respond to P1 incidents within one "
                                                       "hour")]), MATCH, "m")
    assert a.status == "needs_manual_review"


def test_quote_matching_ignores_case_spacing_and_curly_quotes():
    q = Quote(passage=2, quote="Service  credits are CAPPED at 10 % of the monthly fee")
    a = check(answer(status="consistent", differences=[], evidence=[q]), MATCH, "m")
    assert a.status == "consistent" and a.evidence == [q]


def test_unknown_passage_numbers_are_removed():
    a = check(answer(evidence=[Quote(passage=7, quote="x")],
                     differences=[Difference(topic="t", draft_says="a", knowledge_base_says="b",
                                             passage=9)]), MATCH, "m")
    assert a.status == "needs_manual_review"
    assert any("passage 7" in n for n in a.notes) and any("passage 9" in n for n in a.notes)


def test_deviation_without_any_difference_cannot_stand():
    a = check(answer(differences=[]), MATCH, "m")
    assert a.status == "needs_manual_review"
    assert "named no checkable difference" in a.notes[-1]


def test_not_covered_needs_no_quotes():
    a = check(answer(status="not_covered", differences=[], evidence=[],
                     summary="The passages are about other subjects."), MATCH, "m")
    assert a.status == "not_covered" and a.notes == []


@pytest.mark.parametrize("raw", ["Deviates", "DEVIATES", " deviates "])
def test_status_capitalisation_does_not_matter(raw):
    # Capitalisation of enum values is not guaranteed by structured outputs.
    parsed = ClaudeAnswer.model_validate({**answer().model_dump(), "status": raw})
    assert check(parsed, MATCH, "m").status == "deviates"


def test_unknown_status_is_still_refused():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ClaudeAnswer.model_validate({**answer().model_dump(), "status": "probably fine"})


def test_schema_sent_to_claude_lists_the_three_statuses():
    schema = ClaudeAnswer.model_json_schema()
    assert schema["properties"]["status"]["enum"] == ["consistent", "deviates", "not_covered"]
    assert "reasoning" not in str(schema).lower()      # can trigger a refusal


# ---------- When the API does not deliver ----------

def test_no_passages_means_no_api_call():
    c = comparer(reply(answer()))
    a = c.assess(ClauseMatches(DRAFT, []))
    assert a.status == "not_covered" and c._client.requests == [] and c.calls == 0


@pytest.mark.parametrize(("response", "reason"), [
    (reply(answer(), stop="refusal"), "the model declined to answer"),
    (reply(None, stop="max_tokens"), "cut off (LLM_MAX_TOKENS reached)"),
    (reply(None), "expected structure"),
    (ConnectionError("network down"), "the API call failed (ConnectionError: network down)"),
])
def test_failures_mark_only_that_clause_unavailable(response, reason):
    a = comparer(response).assess(MATCH)
    assert a.status == "unavailable" and reason in a.summary


# ---------- Several clauses, cache, cost ----------

def test_all_clauses_by_chunk_id_and_identical_clauses_cached():
    c = comparer(reply(answer()), workers=3)
    out = c.assess_all([MATCH, MATCH])
    assert set(out) == {DRAFT.metadata.chunk_id}
    assert c.calls == 1                                         # MATCH asked once


# ---------- One call per clause ----------

def part_chunk(text, index, clause="4.2", heads=SERVICE):
    return ChunkModel.create(
        text, doc_id="draft.pdf", chunk_index=index, source_file="draft.pdf",
        doc_type=DocType.CONTRACT_DRAFT, section=Section.SERVICE,
        classification_method=ClassificationMethod.CLAUSE_NUMBER_RULE,
        classification_confidence=1.0, clause_id=clause, heading_path=heads,
        element_type=ElementType.TEXT, run_id="r")


SPARES = chunk("Spare parts shall be stocked for ten years after the last delivery.", 3)
ROW = ClauseMatches(part_chunk("Spare parts are stocked for five years.", 7),
                    [SearchHit(SPARES, 0.8), SearchHit(P1, 0.4)])
OTHER_CLAUSE = ClauseMatches(part_chunk("Reports are sent monthly.", 9, clause="4.3",
                                        heads=["4 Service Terms", "4.3 Reporting"]),
                             [SearchHit(CREDITS, 0.5)])


def part_answer(n, status="deviates", passage=1, quote="respond to P1 incidents within one hour"):
    from contract_review.retrieval.compare import PartAnswer
    return PartAnswer(part=n, status=status, summary=f"Part {n}.",
                      differences=[Difference(topic="t", draft_says="a",
                                              knowledge_base_says="b", passage=passage)],
                      evidence=[Quote(passage=passage, quote=quote)])


def test_the_parts_of_a_clause_are_compared_in_one_call():
    from contract_review.retrieval.compare import CLAUSE_SYSTEM, ClauseAnswers
    both = ClauseAnswers(parts=[part_answer(1, passage=1),
                                part_answer(2, passage=3,
                                            quote="stocked for ten years after the last")])
    c = comparer(reply(both), reply(answer()))
    out = c.assess_all([MATCH, ROW, OTHER_CLAUSE])
    assert c.calls_needed([MATCH, ROW, OTHER_CLAUSE]) == 2
    assert c.calls == 2                                  # clause 4.2 (2 parts) + clause 4.3
    clause_req = next(r for r in c._client.requests if r["output_format"] is ClauseAnswers)
    assert clause_req["system"] == CLAUSE_SYSTEM
    text = clause_req["messages"][0]["content"]
    assert "PART 1 (text; its passages: [1], [2])" in text          # P1, CREDITS
    assert "PART 2 (text; its passages: [3], [1])" in text          # SPARES, P1: numbered once
    assert text.count("Service credits are capped") == 1            # each passage once
    a1, a2 = out[DRAFT.metadata.chunk_id], out[ROW.draft.metadata.chunk_id]
    assert a1.status == a2.status == "deviates"
    assert a2.evidence[0].passage == 1                   # clause's [3] = the part's own [1]
    assert OTHER_CLAUSE.draft.metadata.chunk_id in out           # its own call
    assert c.call_log[0].item.endswith("(2 parts)") or c.call_log[1].item.endswith("(2 parts)")


def test_a_quote_from_another_parts_passage_is_removed():
    from contract_review.retrieval.compare import ClauseAnswers
    wrong = ClauseAnswers(parts=[part_answer(1, passage=3, quote="stocked for ten years"),
                                 part_answer(2, passage=3, quote="stocked for ten years")])
    out = comparer(reply(wrong)).assess_all([MATCH, ROW])
    a1 = out[DRAFT.metadata.chunk_id]
    assert a1.status == "needs_manual_review" and not a1.evidence   # [3] is not part 1's
    assert out[ROW.draft.metadata.chunk_id].status == "deviates"


def test_a_part_left_out_is_asked_on_its_own():
    from contract_review.retrieval.compare import ClauseAnswers
    only_first = ClauseAnswers(parts=[part_answer(1)])
    c = comparer(reply(only_first), reply(answer()))
    out = c.assess_all([MATCH, ROW])
    assert c.calls == 2 and len(out) == 2
    assert c._client.requests[1]["output_format"] is ClaudeAnswer   # the missing part alone


def test_a_failed_clause_call_falls_back_to_one_call_per_part():
    c = comparer(TimeoutError("slow"), reply(answer()), reply(answer()))
    out = c.assess_all([MATCH, ROW])
    assert [r["output_format"].__name__ for r in c._client.requests] == [
        "ClauseAnswers", "ClaudeAnswer", "ClaudeAnswer"]
    assert out[DRAFT.metadata.chunk_id].status == "deviates" and len(out) == 2


def test_long_clauses_are_split():
    from contract_review.retrieval.compare import CLAUSE_MAX_PARTS, clause_groups
    many = [ClauseMatches(part_chunk(f"Part {i}.", i), [SearchHit(P1, 0.9)])
            for i in range(CLAUSE_MAX_PARTS + 2)]
    assert [len(g) for g in clause_groups(many)] == [CLAUSE_MAX_PARTS, 2]


def test_token_count_and_cost():
    c = comparer(reply(answer(), tokens=(10_000, 2_000)))
    c.assess(MATCH)
    assert (c.input_tokens, c.output_tokens) == (10_000, 2_000)
    assert c.estimated_cost_usd == pytest.approx(10_000 * 4 / 1e6 + 2_000 * 20 / 1e6)
    assert comparer(reply(answer()), model="claude-unpriced").estimated_cost_usd is None


# ---------- OpenAI (gpt-...) ----------

class FakeOpenAI:
    """Mimics openai.OpenAI().responses.parse(...)."""
    def __init__(self, response):
        self.response, self.requests, self.responses = response, [], self

    def parse(self, **kw):
        self.requests.append(kw)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def openai_reply(parsed=None, status="completed", reason=None, refusal=False,
                 tokens=(1500, 400)):
    content = [SimpleNamespace(type="refusal", refusal="no")] if refusal else \
        [SimpleNamespace(type="output_text", text="{}")]
    return SimpleNamespace(
        output_parsed=parsed, status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=[SimpleNamespace(type="reasoning", content=None),
                SimpleNamespace(type="message", content=content)],
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


def gpt(response, **config):
    client = FakeOpenAI(response)
    return ClauseComparer(LLMConfig(model="gpt-6.2-astra", **config), client=client), client


def test_provider_follows_the_model_name():
    from contract_review.retrieval.compare import api_name, provider_for
    assert provider_for("gpt-6.2-astra") == "openai"
    assert provider_for("claude-opus-5-5") == "anthropic"
    assert api_name("gpt-6.2-astra") == "OpenAI"
    with pytest.raises(ValueError, match="use an OpenAI 'gpt-...' or an Anthropic"):
        LLMConfig(model="llama-4")


def test_openai_request_is_structured_and_not_stored():
    c, client = gpt(openai_reply(answer()), reasoning_effort="high")
    c.assess(MATCH)
    (kw,) = client.requests
    assert kw["model"] == "gpt-6.2-astra" and kw["instructions"] == SYSTEM
    assert kw["text_format"] is ClaudeAnswer and kw["max_output_tokens"] == 8000
    assert kw["store"] is False and kw["reasoning"] == {"effort": "high"}
    assert "[1] Service terms/terms.pdf, page 4" in kw["input"][0]["content"]


def test_openai_default_effort_is_not_sent():
    c, client = gpt(openai_reply(answer()))
    c.assess(MATCH)
    assert "reasoning" not in client.requests[0]


def test_openai_answer_is_checked_like_claudes():
    c, _ = gpt(openai_reply(answer()))
    a = c.assess(MATCH)
    assert a.status == "deviates" and a.model == "gpt-6.2-astra"
    bad = answer(evidence=[Quote(passage=1, quote="made up words")])
    assert gpt(openai_reply(bad))[0].assess(MATCH).status == "needs_manual_review"


@pytest.mark.parametrize("response, reason", [
    (openai_reply(answer(), refusal=True), "the model declined to answer"),
    (openai_reply(None, status="incomplete", reason="max_output_tokens"),
     "cut off: its reasoning and answer reached LLM_MAX_TOKENS"),
    (openai_reply(None, status="incomplete", reason="content_filter"),
     "the answer was incomplete (content_filter)"),
    (openai_reply(None), "expected structure"),
    (TimeoutError("slow"), "the API call failed (TimeoutError: slow)"),
])
def test_openai_failures_mark_the_clause_unavailable(response, reason):
    a = gpt(response)[0].assess(MATCH)
    assert a.status == "unavailable" and reason in a.summary


def test_openai_tokens_and_cost():
    c, _ = gpt(openai_reply(answer(), tokens=(10_000, 2_000)))
    c.assess(MATCH)
    assert (c.input_tokens, c.output_tokens) == (10_000, 2_000)
    assert c.estimated_cost_usd == pytest.approx((10_000 * 8 + 2_000 * 40) / 1e6)


def test_a_call_can_allow_a_longer_answer():
    c, client = gpt(openai_reply(answer()))
    c.ask("sys", "content", ClaudeAnswer, max_tokens=16000)
    c.assess(MATCH)
    assert [r["max_output_tokens"] for r in client.requests] == [16000, 8000]


def test_every_call_is_recorded_with_its_tokens(tmp_path):
    import csv

    from contract_review.retrieval.compare import write_usage_csv
    reply = openai_reply(answer(), tokens=(1500, 400))
    reply.usage.input_tokens_details = SimpleNamespace(cached_tokens=1024)
    reply.usage.output_tokens_details = SimpleNamespace(reasoning_tokens=300)
    c, client = gpt(reply)
    c.assess(MATCH)
    client.response = TimeoutError("slow")
    c.ask("sys", "x", ClaudeAnswer, purpose="overview and suggestions", item="all clauses")
    ok, failed = c.call_log
    assert (ok.purpose, ok.status, ok.input_tokens, ok.cached_input_tokens, ok.output_tokens,
            ok.reasoning_tokens) == ("clause comparison", "ok", 1500, 1024, 400, 300)
    assert ok.item.startswith("4.2 Service Levels (text): The Supplier shall respond")
    assert ok.cost_usd == pytest.approx((1500 * 8 + 400 * 40) / 1e6)
    assert failed.status.startswith("the API call failed (TimeoutError")
    assert (failed.input_tokens, failed.output_tokens) == (0, 0)
    assert c.calls == 1                                   # a call that never reached the API

    path = write_usage_csv(c.call_log, tmp_path / "usage.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert [r["call"] for r in rows] == ["1", "2", "TOTAL"]
    assert rows[0]["total_tokens"] == "1900" and rows[0]["model"] == "gpt-6.2-astra"
    assert rows[-1]["status"] == "1 ok" and rows[-1]["input_tokens"] == "1500"


class Sequence(FakeOpenAI):
    """Answers one response after the other."""
    def parse(self, **kw):
        self.requests.append(kw)
        return self.response.pop(0)


def test_cut_off_answer_is_asked_again_with_low_effort(tmp_path):
    import csv

    from contract_review.retrieval.compare import write_usage_csv
    client = Sequence([openai_reply(None, status="incomplete", reason="max_output_tokens",
                                    tokens=(900, 8000)),
                       openai_reply(answer(), tokens=(900, 700))])
    c = ClauseComparer(LLMConfig(model="gpt-6.2-astra", reasoning_effort="high"),
                       client=client)
    assert c.assess(MATCH).status != "unavailable"              # the retry answered
    assert [r.get("reasoning") for r in client.requests] == [{"effort": "high"},
                                                            {"effort": "low"}]
    assert [r["max_output_tokens"] for r in client.requests] == [8000, 8000]   # same limit
    first, retry = c.call_log
    assert first.status.startswith("the answer was cut off") and first.effort == "high"
    assert (retry.status, retry.effort) == ("ok", "low") and "(retry, low effort)" in retry.item
    rows = list(csv.DictReader(write_usage_csv(c.call_log, tmp_path / "u.csv")
                               .open(encoding="utf-8-sig")))
    assert [r["reasoning_effort"] for r in rows] == ["high", "low", ""]


def test_no_second_retry_and_no_retry_at_low_effort():
    cut = openai_reply(None, status="incomplete", reason="max_output_tokens")
    c, client = gpt(cut)
    assert c.assess(MATCH).status == "unavailable" and len(client.requests) == 2
    c, client = gpt(cut, reasoning_effort="low")
    c.assess(MATCH)
    assert len(client.requests) == 1                           # already low: nothing to lower


def test_claude_takes_no_effort_so_is_not_retried():
    client = FakeClient(reply(None, stop="max_tokens"))
    c = ClauseComparer(LLMConfig(), client=client)
    c.assess(MATCH)
    assert len(client.requests) == 1 and c.call_log[0].effort == ""


def test_a_model_per_task():
    cfg = LLMConfig(model="gpt-6.2-astra", tidy_model="gpt-6.2-sol", score_model="gpt-6.2-sol",
                    reasoning_effort="medium")
    tidy = cfg.for_task(cfg.tidy_model)
    assert (tidy.model, tidy.reasoning_effort, tidy.max_tokens) == ("gpt-6.2-sol", "medium",
                                                                    8000)
    assert cfg.for_task(None) is cfg and cfg.for_task("gpt-6.2-astra") is cfg
    with pytest.raises(ValueError):
        LLMConfig(model="gpt-6.2-astra", tidy_model="llama-4")


def test_task_models_from_env(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in ("LLM_MODEL", "LLM_TIDY_MODEL", "LLM_SCORE_MODEL"):
        os.environ.pop(var, None)
    env = tmp_path / "t.env"
    env.write_text("LLM_MODEL=gpt-6.2-astra\nLLM_TIDY_MODEL=gpt-6.2-sol\n"
                   "LLM_SCORE_MODEL=gpt-6.2-sol\n")
    cfg = LLMConfig.from_env(env)
    assert (cfg.tidy_model, cfg.score_model) == ("gpt-6.2-sol", "gpt-6.2-sol")


def test_overview_call_goes_through_openai_too():
    from contract_review.retrieval.report import Overview
    ov = Overview(executive_summary="ok", teams=[], priorities=[])
    c, client = gpt(openai_reply(ov))
    assert c.ask("sys", "content", Overview) == (ov, None)
    assert client.requests[0]["text_format"] is Overview


# ---------- Setup ----------

@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for var in [*ENV_NAMES.values(), "ANTHROPIC_API_KEY", "OPENAI_API_KEY"]:
        os.environ.pop(var, None)
    return tmp_path / ".env"


def test_missing_api_key_is_explained(env):
    with pytest.raises(CompareError, match="ANTHROPIC_API_KEY is not set"):
        ClauseComparer(LLMConfig())
    with pytest.raises(CompareError, match="OPENAI_API_KEY is not set"):
        ClauseComparer(LLMConfig(model="gpt-6.2-astra"))


def test_compare_model_from_env(env):
    env.write_text("LLM_MODEL=gpt-6.2-astra\nLLM_COMPARE_MODEL=gpt-6.2-sol\n")
    c = LLMConfig.from_env(env)
    assert (c.model, c.compare_model) == ("gpt-6.2-astra", "gpt-6.2-sol")
    assert c.for_comparison().model == "gpt-6.2-sol"
    assert LLMConfig(model="gpt-6.2-astra").for_comparison().model == "gpt-6.2-astra"
    with pytest.raises(ValueError, match="use an OpenAI"):
        LLMConfig(model="gpt-6.2-astra", compare_model="llama-4")


def test_effort_from_env(env):
    env.write_text("LLM_MODEL=gpt-6.2-astra\nLLM_REASONING_EFFORT=High\n")
    c = LLMConfig.from_env(env)
    assert (c.model, c.reasoning_effort) == ("gpt-6.2-astra", "high")
    with pytest.raises(ValueError, match="reasoning_effort must be one of"):
        LLMConfig(model="gpt-6.2-astra", reasoning_effort="extreme")


def test_settings_from_env(env):
    assert LLMConfig.from_env(env) == LLMConfig()
    env.write_text("LLM_MODEL=claude-sonnet-5-5\nLLM_MAX_TOKENS=12000\nLLM_WORKERS=2\n")
    assert LLMConfig.from_env(env) == LLMConfig("claude-sonnet-5-5", 12000, 2)


@pytest.mark.parametrize(("line", "message"), [
    ("LLM_MAX_TOKENS=lots", "LLM_MAX_TOKENS must be a whole number"),
    ("LLM_MAX_TOKENS=100", "max_tokens must be 1000 or more"),
    ("LLM_WORKERS=50", "workers must be 1-16"),
])
def test_bad_settings_refused(env, line, message):
    env.write_text(line + "\n")
    with pytest.raises(ValueError, match=message):
        LLMConfig.from_env(env)


# ---------- The real API (opt-in) ----------

@pytest.mark.opt_in("RUN_LLM", reason="calls the API of LLM_MODEL (costs a little)")
def test_real_model_finds_the_different_response_time(monkeypatch):
    from pathlib import Path

    from contract_review.retrieval.compare import PROVIDERS, provider_for
    monkeypatch.setattr(os, "environ", dict(os.environ))   # values from .env stay in this test
    config = LLMConfig.from_env(Path(__file__).resolve().parents[2] / ".env")
    key = PROVIDERS[provider_for(config.model)][0]
    if not (os.environ.get(key) or "").strip():
        pytest.skip(f"RUN_LLM=1 but {key} is empty in .env")
    a = ClauseComparer(config).assess(MATCH)
    assert isinstance(a, Assessment), a
    assert a.status == "deviates", a.summary
    assert any("hour" in (d.draft_says + d.knowledge_base_says).lower() for d in a.differences)
