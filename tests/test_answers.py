import json
import time

import anthropic
import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from agentic_rag.api import create_app
from agentic_rag.evaluation.answers import has_fact, score, summarise
from agentic_rag.evaluation.questions import Evidence, Question
from agentic_rag.evaluation.rescore import rescore
from agentic_rag.llm import LLMError, QuotaExhausted, Reply, connect
from agentic_rag.llm.anthropic import Anthropic
from agentic_rag.llm.openai_compatible import OpenAICompatible
from agentic_rag.llm.providers import Retrying
from agentic_rag.rag.answer import Answerer, Draft
from agentic_rag.rag.passages import KeywordSearch, Passage


class Value(BaseModel):
    value: str


def openai_reply(content, finish="stop"):
    choice = {"message": {"content": content}, "finish_reason": finish}
    usage = {"prompt_tokens": 7, "completion_tokens": 3}
    return httpx.Response(200, json={"model": "served", "choices": [choice], "usage": usage})


def openai(handler):
    return OpenAICompatible(
        "x:m", "m", "http://llm/v1/", "secret", transport=httpx.MockTransport(handler)
    )


def test_openai_adapter_sends_the_schema_and_reads_the_reply():
    seen = []

    def handler(request):
        seen.append(request)
        return openai_reply('{"value": "a"}')

    reply = openai(handler).generate("sys", "user", Value)
    assert (reply.output.value, reply.model, reply.input_tokens) == ("a", "served", 7)
    assert str(seen[0].url) == "http://llm/v1/chat/completions"
    schema = json.loads(seen[0].content)["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False and schema["required"] == ["value"]


@pytest.mark.parametrize(
    ("response", "retryable"),
    [
        (httpx.Response(429, text="slow down"), True),
        (httpx.Response(401, text="bad key"), False),
        (httpx.Response(402, text="no credit"), False),
        (openai_reply('{"value"', "length"), True),
        (openai_reply("", "content_filter"), False),
        (openai_reply('{"other": 1}'), True),
    ],
)
def test_openai_adapter_reports_failures_without_the_key(response, retryable):
    with pytest.raises(LLMError) as e:
        openai(lambda _: response).generate("s", "u", Value)
    assert e.value.retryable is retryable
    assert "secret" not in str(e.value)


def claude(stop_reason, text):
    seen = []

    def handler(request):
        seen.append(request)
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }
        return httpx2.Response(200, json=body)

    client = anthropic.Anthropic(
        api_key="k",
        base_url="http://claude",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return Anthropic("claude-opus-5-6", client=client), seen


def test_claude_adapter_request_and_reply():
    llm, seen = claude("end_turn", '{"value": "a"}')
    reply = llm.generate("sys", "user", Value)
    assert (reply.output.value, reply.input_tokens, reply.output_tokens) == ("a", 5, 2)
    body = json.loads(seen[0].content)
    assert body["fallbacks"] == "default" and body["output_config"]["effort"] == "medium"
    assert "temperature" not in body


def test_claude_refusal_is_an_error_not_an_answer():
    llm, _ = claude("refusal", "")
    with pytest.raises(LLMError, match="refusal"):
        llm.generate("s", "u", Value)


class Scripted:
    """Plays back outputs or errors, and keeps the prompts it was sent."""

    name = "test:scripted"

    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return Reply(output, "scripted", 1, 1, 0.0)


def test_retry_only_when_it_can_help():
    ok = Value(value="a")
    assert Retrying(Scripted(LLMError("x", True), ok), pause=0).generate("", "", Value).output == ok
    with pytest.raises(LLMError):
        Retrying(Scripted(LLMError("x", False), ok), pause=0).generate("", "", Value)


def test_connect_names_what_is_wrong(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for name, message in [
        ("qwen", "provider:model"),
        ("nope:x", "unknown provider"),
        ("gemini:x", "GEMINI_API_KEY"),
    ]:
        with pytest.raises(ValueError, match=message):
            connect(name)
    assert connect("local:qwen3-4b").name == "local:qwen3-4b"


def passage(n, text, doc="d"):
    return Passage(f"{doc}/c{n}", doc, "Glass standard", ["Factors"], text, n, n, "http://x")


GLASS = passage(1, "Annealed glass shall have a factor of safety of 3.0")
PAINT = passage(2, "Paint shall be blue")


def draft(citations, answer="It is 3.0.", answered=True, verdict="not applicable"):
    return Draft(citations=citations, answer=answer, answered=answered, verdict=verdict)


def ask(output, k=2):
    llm = Scripted(output)
    search = KeywordSearch([PAINT, GLASS])
    return Answerer(search, llm, k).ask("What is the factor of safety for annealed glass?"), llm


def test_citation_numbers_become_passages_and_invented_ones_are_dropped():
    answer, llm = ask(draft([1, 9, 1]), k=1)
    assert [p.chunk_id for p in answer.citations] == ["d/c1"]
    assert answer.invalid_citations == 1 and answer.supported
    assert "[1] Glass standard > Factors (page 1)" in llm.prompts[0]


def test_an_answer_with_no_valid_citation_is_not_supported():
    assert not ask(draft([7]))[0].supported


def test_facts_match_whole_values_only():
    assert has_fact("from \u2212190 \u00b0C", ["-190"])
    assert has_fact("a factor of 1.4.", ["1.4"]) and has_fact("55V", ["55"])
    assert not has_fact("1.45, 11.4 and section 1.4.2", ["1.4"])


def test_scoring_separates_search_from_answering():
    known = Question(
        "q1", "lookup", "?", "3.0", [Evidence("d", 1, "safety of 3.0")], facts=[["3.0"]]
    )
    unknown = Question("q2", "unanswerable", "?", "none", [])
    right = score(known, ask(draft([1]))[0])
    miscited = score(known, ask(draft([]))[0])
    made_up = score(unknown, ask(draft([1]))[0])
    declined = score(unknown, ask(draft([], "Not given.", answered=False))[0])
    assert right["correct"] and right["evidence_cited"] == 1
    assert miscited["evidence_found"] == 1 and miscited["evidence_cited"] == 0
    assert not made_up["correct"] and declined["correct"]
    failed = {"id": "q3", "type": "lookup", "error": "x"}
    summary = summarise([right, miscited, made_up, declined, failed])
    assert summary["errors"] == 1 and summary["declined_unanswerable"] == 0.5


def test_compliance_needs_the_right_verdict():
    q = Question("q", "compliance", "?", "", [Evidence("d", 1, "3.0")], "fail", facts=[["3.0"]])
    assert not score(q, ask(draft([1], verdict="pass"))[0])["correct"]
    assert score(q, ask(draft([1], verdict="fail"))[0])["correct"]


def test_api():
    llm = Scripted(draft([1]), LLMError("internal detail", True))
    app = create_app(lambda: Answerer(KeywordSearch([GLASS, PAINT]), llm))
    with TestClient(app) as client:
        assert client.get("/health").json()["search"] == "bm25"
        body = client.post("/ask", json={"question": "annealed glass factor?"}).json()
        assert body["supported"] and body["citations"][0]["first_page"] == 1
        failed = client.post("/ask", json={"question": "annealed glass factor?"})
        assert failed.status_code == 503 and "internal" not in failed.text
        assert client.post("/ask", json={"question": ""}).status_code == 422


def test_daily_quota_is_told_apart_from_the_minute_limit():
    def limited(quota):
        body = {"quotaId": quota, "retryDelay": "34s"}
        return openai(lambda _: httpx.Response(429, text=json.dumps(body, indent=1)))

    with pytest.raises(LLMError) as e:
        limited("GenerateRequestsPerMinutePerProjectPerModel-FreeTier").generate("s", "u", Value)
    assert e.value.retryable and e.value.wait == 34
    with pytest.raises(QuotaExhausted) as e:
        limited("GenerateRequestsPerDayPerProjectPerModel-FreeTier").generate("s", "u", Value)
    assert not e.value.retryable


def test_pacing_spreads_requests_and_is_not_counted_as_latency():
    llm = OpenAICompatible(
        "x:m",
        "m",
        "http://llm/v1/",
        transport=httpx.MockTransport(lambda _: openai_reply('{"value": "a"}')),
        per_minute=300,
    )
    started = time.monotonic()
    replies = [llm.generate("s", "u", Value) for _ in range(3)]
    assert time.monotonic() - started >= 0.4
    assert replies[-1].seconds < 0.15


def test_rescoring_a_saved_answer_follows_the_new_facts():
    old = Question("q", "lookup", "?", "3.0", [Evidence("d", 1, "3.0")], facts=[["9"]])
    row = score(old, ask(draft([1]))[0])
    assert not row["correct"]
    new = Question("q", "lookup", "?", "3.0", [Evidence("d", 1, "3.0")], facts=[["3.0"]])
    again = rescore(row, new, {p.chunk_id: p for p in (GLASS, PAINT)})
    assert again["correct"] and again["cited"] == row["cited"]


def test_reject_and_verdict_phrases():
    both = Question("q", "lookup", "?", "", [Evidence("d", 1, "3.0")], facts=[["3.0"]])
    both.reject = ["not contain"]
    assert score(both, ask(draft([1], answer="It is 3.0."))[0])["correct"]
    partly = "Glass is 3.0. The passages do not contain the other value."
    assert not score(both, ask(draft([1], answer=partly))[0])["correct"]
    none = Question("q", "compliance", "?", "", [Evidence("d", 1, "3.0")], "insufficient")
    none.verdict_phrases = ["no requirement"]
    assert score(none, ask(draft([1], answer="There is no requirement."))[0])["correct"]
