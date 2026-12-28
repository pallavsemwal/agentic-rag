import argparse
import json

import pytest
from fastapi.testclient import TestClient

from agentic_rag import api
from agentic_rag.agent import Agent
from agentic_rag.agent.graph import interleave, tidy
from agentic_rag.agent.prompts import Plan, Queries
from agentic_rag.api import create_app
from agentic_rag.evaluation import agent as runner
from agentic_rag.evaluation.agent import Stopped, Store, StoredLLM
from agentic_rag.llm import LLMError, QuotaExhausted, Reply
from agentic_rag.rag.answer import Draft
from agentic_rag.rag.passages import Passage


def passage(name: str, text: str = "") -> Passage:
    return Passage(name, "d", f"Report {name}", [], text or name, 1, 1, "https://example.test")


class Search:
    name = "fake"

    def __init__(self, results):
        self.results, self.asked = results, []

    def search(self, query, k, without=frozenset()):
        self.asked.append(query)
        return [passage(n) for n in self.results.get(query, [])][:k]


class Model:
    """Answers once `needs` is among the passages. Returns prepared queries in turn."""

    name = "fake"

    def __init__(self, needs="x", queries=()):
        self.needs, self.queries, self.prompts = needs, list(queries), []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        if schema is Queries:
            queries = self.queries.pop(0)
            if isinstance(queries, Exception):
                raise queries
            return Reply(Queries(queries=queries), "fake", 1, 1, 0.1)
        known = f"Report {self.needs} " in user
        text = "It is there." if known else "Not found."
        draft = Draft(
            citations=[1] if known else [], answer=text, answered=known, verdict="not applicable"
        )
        return Reply(draft, "fake", 1, 1, 0.1)


def test_interleave_takes_turns_and_skips_repeats():
    a, b, c = passage("a"), passage("b"), passage("c")
    assert interleave([[a, b], [a, c]], 3) == [a, b, c]
    assert interleave([[a, b], [c]], 2) == [a, c]


def test_tidy_drops_blanks_repeats_and_tried_queries():
    assert tidy([" A ", "a", "", "tried", "b", "c"], ["Tried"], 2) == ["A", "b"]


def test_without_plan_and_retries_it_is_one_search_and_one_answer():
    model = Model(needs="z")
    out = Agent(Search({"q": ["a"]}), model, plan=False, retries=0).ask("q")
    assert (out.tried, out.retries, out.shown, len(model.prompts)) == (["q"], 0, False, 1)


def test_a_failed_answer_leads_to_a_new_search_that_adds_passages():
    search = Search({"q": ["a", "b"], "better": ["b", "x"]})
    model = Model(queries=[["better"]])
    out = Agent(search, model, plan=False).ask("q")
    assert out.shown and out.retries == 1 and out.tried == ["q", "better"]
    assert [p.chunk_id for p in out.answer.passages] == ["a", "b", "x"]
    assert "Problem: the passages lack the answer" in model.prompts[1]


def test_it_stops_after_the_allowed_retries():
    model = Model(needs="never", queries=[["1"], ["2"], ["3"]])
    out = Agent(Search({}), model, plan=False, retries=2).ask("q")
    assert (out.retries, out.tried, out.shown) == (2, ["q", "1", "2"], False)


@pytest.mark.parametrize("queries", [["q"], [], LLMError("down")])
def test_it_stops_if_there_is_nothing_new_to_search(queries):
    model = Model(needs="never", queries=[queries])
    out = Agent(Search({}), model, plan=False).ask("q")
    assert out.tried == ["q"] and not out.shown


def test_a_split_question_is_searched_in_parts_and_as_a_whole():
    search = Search({"q": ["a", "b"], "one": ["x"], "two": ["c"]})
    out = Agent(search, Model(queries=[["one", "two"]]), retries=0, k=3).ask("q")
    assert out.tried == ["q", "one", "two"]
    assert [p.chunk_id for p in out.answer.passages] == ["a", "x", "c"]


def test_a_single_planned_query_leaves_the_question_unchanged():
    out = Agent(Search({"q": ["x"]}), Model(queries=[["q reworded"]])).ask("q")
    assert out.tried == ["q"] and out.shown


def test_stored_replies_are_reused_within_a_run_and_still_counted(tmp_path):
    model, store = Model(), Store(tmp_path / "r.jsonl")
    for run in (1, 1, 2):
        llm = StoredLLM(model, store, run)
        assert llm.generate("s", "u", Draft).output.answer == "Not found."
        assert len(llm.used) == 1
    assert len(model.prompts) == 2
    again = StoredLLM(None, Store(tmp_path / "r.jsonl"))
    again.llm = model
    again.generate("s", "u", Draft)
    assert len(model.prompts) == 2


def test_a_used_up_quota_stops_the_experiment(tmp_path):
    model = Model(needs="never", queries=[QuotaExhausted("today")])
    llm = StoredLLM(model, Store(tmp_path / "r.jsonl"))
    with pytest.raises(Stopped):
        Agent(Search({}), llm, plan=False).ask("q")


def test_runner_writes_every_arm(tmp_path, monkeypatch):
    questions = [
        {"id": "u", "type": "unanswerable", "question": "nothing", "answer": "", "evidence": []},
        {
            "id": "l",
            "type": "lookup",
            "question": "where",
            "answer": "there",
            "evidence": [{"doc_id": "d", "page": 1, "quote": "x"}],
            "facts": [["there"]],
        },
    ]
    (tmp_path / "q.jsonl").write_text("\n".join(json.dumps(q) for q in questions))
    monkeypatch.setattr(runner, "load", lambda _: [passage("a"), passage("x")])
    monkeypatch.setattr(runner, "connect", lambda _: Model(queries=[["p"]] * 9))
    monkeypatch.setattr(runner, "from_folder", lambda *_: Search({"where": ["a"], "p": ["x"]}))
    argv = ["rag-agent", "--model", "m", "--vectors", "v", "--arms", "fixed", "retry"]
    argv += ["--questions", str(tmp_path / "q.jsonl"), "--out", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr("agentic_rag.rag.answer.review", passes)
    runner.main()
    fixed, retry = (
        json.loads((tmp_path / f"out/{a}-1.summary.json").read_text()) for a in ("fixed", "retry")
    )
    assert (fixed["correct_answerable"], retry["correct_answerable"]) == (0, 1)
    # This model takes the bait on the unanswerable question once "x" is found, and that must count.
    assert (fixed["success"], fixed["wrong_shown"]) == (0.5, 0)
    assert (retry["success"], retry["wrong_shown"]) == (0.5, 1)
    assert retry["searches_mean"] == 2


def passes(*_):
    from agentic_rag.rag.review import Review

    return Reply(Review(asked="", found="", problem="none", confidence=100), "fake", 1, 1, 0.1)


def test_api_with_the_agent():
    search = Search({"where is it": ["a"], "better": ["x"]})
    build = lambda: Agent(search, Model(queries=[["where is it"], ["better"]]))
    with TestClient(create_app(build, lambda: None)) as client:
        assert client.get("/health").json()["search"] == "fake"
        body = client.post("/ask", json={"question": "where is it"}).json()
    assert body["supported"] and body["searches"] == ["where is it", "better"]
    assert body["llm_seconds"] == pytest.approx(0.4)  # plan, answer, rewrite, answer


def test_the_agent_and_its_second_reading_are_on_by_default(monkeypatch):
    for name in ("RAG_AGENT", "RAG_REVIEWER", "RAG_VECTORS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RAG_REVISIONS", "0")
    monkeypatch.setattr(api, "load", lambda path: [])
    monkeypatch.setattr(api, "KeywordSearch", lambda passages: None)
    monkeypatch.setattr(api, "connect", lambda name: name)
    built = api.from_environment()
    assert isinstance(built, Agent) and built.answerer.reviewer == built.llm
    monkeypatch.setenv("RAG_REVIEWER", "none")
    assert api.from_environment().answerer.reviewer is None
    monkeypatch.setenv("RAG_AGENT", "0")
    assert not isinstance(api.from_environment(), Agent)


def test_technical_words_add_one_search():
    class Planner(Model):
        def generate(self, system, user, schema):
            if schema is Plan:
                assert "everyday words" in system
                plan = Plan(queries=["q"], technical="q in technical words")
                return Reply(plan, "fake", 1, 1, 0.1)
            return super().generate(system, user, schema)

    search = Search({"q": ["a"], "q in technical words": ["x"]})
    outcome = Agent(search, Planner(), technical=True).ask("q")
    assert search.asked == ["q", "q in technical words"] and outcome.shown


def test_changes_are_added_to_an_arm():
    assert runner.arm_name("versions+complete+checklist") == "versions+complete+checklist"
    for wrong in ("versions+other", "other", "complete"):
        with pytest.raises(argparse.ArgumentTypeError):
            runner.arm_name(wrong)
