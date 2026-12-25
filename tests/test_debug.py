import json

import pytest
from fastapi.testclient import TestClient

from agentic_rag.debug.app import create_app, read_env
from agentic_rag.debug.trace import Debugger, highlight
from agentic_rag.llm import LLMError, Reply
from agentic_rag.llm.providers import Retrying
from agentic_rag.rag.answer import SYSTEM, Draft

TEXTS = [
    "Paint shall be blue",
    "Annealed glass shall have a factor of safety of 3.0",
    "Glass panes are cleaned before the test of glass",
    "Bolts shall have a safety factor",
]
QUESTION = "What is the factor of safety for annealed glass?"


class Scripted:
    name = "test:scripted"

    def __init__(self, *outputs):
        self.outputs = list(outputs)

    def generate(self, system, user, schema):
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return Reply(output, "scripted", 10, 5, 0.1)


@pytest.fixture
def make(tmp_path):
    def write(path, rows):
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    chunk = {"doc_id": "d", "path": ["Factors"], "kind": "text", "tokens": 9}
    write(tmp_path / "documents.jsonl", [{"doc_id": "d", "title": "Glass", "url": "http://x"}])
    write(
        tmp_path / "chunks.jsonl",
        [
            chunk | {"chunk_id": f"d/c{n}", "text": t, "first_page": n, "last_page": n}
            for n, t in enumerate(TEXTS)
        ],
    )
    evidence = {"doc_id": "d", "page": 1, "quote": "factor of safety of 3.0"}
    question = {"id": "q1", "type": "lookup", "question": QUESTION, "answer": "3.0"}
    write(tmp_path / "q.jsonl", [question | {"evidence": [evidence], "facts": [["3.0"]]}])

    def build(*outputs):
        def connect(name):
            if name == "none:x":
                raise ValueError("unknown provider")
            return Retrying(Scripted(*outputs), pause=0)

        return Debugger(tmp_path, tmp_path / "q.jsonl", connect)

    return build


def draft(citations, answer="It is 3.0."):
    return Draft(citations=citations, answer=answer, answered=True, verdict="not applicable")


def test_trace_matches_the_pipeline(make):
    debugger = make(draft([1, 9]))
    trace = debugger.run(QUESTION, "test:x", k=2, question_id="q1")
    sent = [p["chunk_id"] for p in trace["passages"] if p["sent"]]
    assert sent == [p.chunk_id for p in debugger.search.search(QUESTION, 2)]
    for p in trace["passages"]:
        assert sum(p["terms"].values()) == pytest.approx(p["score"], rel=1e-5)
    assert trace["call"]["system"] == SYSTEM and QUESTION in trace["call"]["user"]
    assert trace["answer"]["citations"] == [1] and trace["answer"]["invalid_citations"] == 1
    assert trace["score"]["correct"]
    json.dumps(trace)


def test_evidence_rank_agrees_with_the_result_list(make):
    debugger = make()
    trace = debugger.run(QUESTION, "", question_id="q1", generate=False)
    [evidence] = trace["expected"]["evidence"]
    [holder] = [p for p in trace["passages"] if p["evidence"]]
    assert evidence["rank"] == holder["rank"] and trace["call"] is None
    # Equal scores keep corpus order, as search does.
    scores = debugger.search.index.scores("nothing")
    scores[:] = 1
    assert debugger.evidence(debugger.questions["q1"], scores)[0]["rank"] == 2


def test_an_edited_question_is_not_scored(make):
    trace = make(draft([1])).run(QUESTION + " Really?", "test:x", question_id="q1")
    assert trace["expected"] is None and trace["score"] is None


def test_every_attempt_is_kept(make):
    bad = LLMError("does not fit", True, '{"broken"')
    call = make(bad, draft([1])).run(QUESTION, "test:x")["call"]
    assert [bool(a["error"]) for a in call["attempts"]] == [True, False]
    assert call["attempts"][0]["raw"] == '{"broken"'
    failed = make(LLMError("bad key")).run(QUESTION, "test:x")
    assert failed["error"] == "bad key" and failed["answer"] is None and failed["passages"]
    assert make().run(QUESTION, "none:x")["error"] == "unknown provider"


def test_highlight_uses_the_index_tokenizer_and_loses_nothing():
    text = "The factors, of NASA-STD-5001B."
    pieces = highlight(text, {"factor", "nasa-std-5001b"})
    assert "".join(p for p, _ in pieces) == text
    assert [p for p, hit in pieces if hit] == ["factors", "NASA-STD-5001B"]


def test_page_endpoints(make, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "a.jsonl").write_text('{"id": "q1", "correct": true}\n')
    with TestClient(create_app(make(draft([1])), [runs])) as client:
        assert "RAG debugger" in client.get("/").text
        status = client.get("/api/status")
        assert "secret" not in status.text and status.json()["passages"] == 4
        body = {"question": QUESTION, "model": "test:x"}
        assert client.post("/api/ask", json=body).json()["answer"]["text"] == "It is 3.0."
        assert len(client.get("/api/history").json()) == 1
        assert client.get("/api/questions").json()[0]["evidence"][0]["rank"] == 1
        assert client.get("/api/runs").json()[0]["rows"][0]["correct"]
        assert client.get("/api/documents").json()[0]["chunks"] == 4
        assert len(client.get("/api/documents/d").json()["chunks"]) == 4
        assert client.get("/api/documents/nope").status_code == 404


def test_env_file_never_overrides_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_TEST_A", "kept")
    monkeypatch.setenv("RAG_TEST_B", "")
    monkeypatch.delenv("RAG_TEST_B")
    (tmp_path / ".env").write_text('# note\nRAG_TEST_A=new\nRAG_TEST_B="b"\n')
    read_env(tmp_path / ".env")
    import os

    assert (os.environ["RAG_TEST_A"], os.environ["RAG_TEST_B"]) == ("kept", "b")
