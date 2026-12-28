import json

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.library import Library
from agentic_rag.llm import LLMError, Reply
from agentic_rag.rag.answer import Answerer
from agentic_rag.rag.document_summary import (
    DocumentSummariser,
    Point,
    Points,
    Verdict,
    Verdicts,
    pick,
)
from agentic_rag.rag.passages import KeywordSearch, load


class Writer:
    """Returns fixed points, and a review that rejects the points whose number is in `bad`."""

    name = "fake:writer"

    def __init__(self, *points, bad=(), review_fails=False):
        self.points, self.bad, self.review_fails, self.calls = points, bad, review_fails, 0

    def generate(self, system, user, schema):
        self.calls += 1
        if schema is Points:
            points = [Point(citations=c, label="result", text=t) for t, c in self.points]
            return Reply(Points(points=points), "fake", 10, 5, 1.0)
        if self.review_fails:
            raise LLMError("busy", retryable=True)
        count = user.count("Its passages:")
        verdicts = [
            Verdict(point=n, reason="no", supported=n not in self.bad) for n in range(1, count + 1)
        ]
        return Reply(Verdicts(verdicts=verdicts), "fake", 10, 5, 1.0)


CHUNKS = [
    ("R1", ["Abstract"], "A bracket was tested to 40 kN."),
    ("R1", ["Results"], "It failed at 52 kN."),
    ("R1", ["References"], "Smith, 1999, see NASA-STD-5001."),
    ("S1", ["1. Scope"], "This standard gives factors of safety."),
]
STANDARD = {"number": "NASA-STD-5001", "revision": "Revision B", "approved": "", "draft": False}


@pytest.fixture
def folder(tmp_path):
    documents = [
        {"doc_id": "R1", "title": "Bracket Test", "url": "https://x.test/R1", "pages": 3},
        {"doc_id": "S1", "title": "Factors", "url": "", "standard": {**STANDARD, "current": True}},
        {"doc_id": "COPY", "title": "Bracket Test", "url": "", "duplicate_of": "R1"},
        {"doc_id": "SCAN", "title": "No Text", "url": ""},
    ]
    chunks = [
        {"chunk_id": f"{d}/c{i}", "doc_id": d, "path": path, "kind": "text", "text": text}
        | {"first_page": i, "last_page": i, "tokens": 9}
        for i, (d, path, text) in enumerate(CHUNKS, 1)
    ]
    for name, content in (("documents", documents), ("chunks", chunks)):
        text = "".join(json.dumps(r) + "\n" for r in content)
        (tmp_path / f"{name}.jsonl").write_text(text)
    edge = {"source": "R1", "target": "S1", "kind": "NASA standard", "number": "NASA-STD-5001"}
    edge |= {"edition": "", "status": "no edition named", "count": 1}
    edge |= {"places": [{"chunk_id": "R1/c3", "page": 3, "quote": "see NASA-STD-5001"}]}
    (tmp_path / "references.jsonl").write_text(json.dumps(edge) + "\n")
    return tmp_path


def test_points_that_fail_a_check_are_dropped_with_the_reason(folder):
    passages = [p for p in load(folder) if p.doc_id == "R1"]
    llm = Writer(
        ("It was tested to 40 kN.", [1]),
        ("It failed at 60 kN.", [2]),
        ("It failed.", [9]),
        ("It never failed.", [2]),
        bad=[2],
    )
    s = DocumentSummariser(llm, llm).summarise(passages)
    assert [(p.text, p.pages) for p in s.points] == [("It was tested to 40 kN.", [1])]
    assert [reason for _, reason in s.dropped] == [
        "not in the cited passages: 60 kN",
        "no valid citation",
        "review: no",
    ]
    assert s.reviewed and s.calls == 2


def test_a_long_document_gives_every_section_before_repeating_one(folder):
    base = load(folder)[0]
    long = [
        type(base)(f"R/c{i}", "R", "R", [section], "word " * 100, i, i, "")
        for i, section in enumerate(
            ["Title"] * 4 + ["Body"] * 20 + ["Other"] * 3 + ["Conclusions"] * 2 + ["References"] * 9
        )
    ]
    chosen = pick(long, 800)
    assert [p.path[0] for p in chosen] == ["Title"] * 4 + ["Body", "Other"] + ["Conclusions"] * 2
    assert pick(long, 10**6) == long


def test_a_summary_is_written_once_unless_its_review_failed(folder):
    llm = Writer(("It was tested to 40 kN.", [1]))
    library = Library(folder, load(folder))
    assert library.summary("R1", llm, llm)[1] is False
    again, kept = Library(folder, load(folder)).summary("COPY", llm, llm)  # also after a restart
    assert kept and again.points[0].pages == [1] and llm.calls == 2
    broken = Writer(("It failed.", [2]), review_fails=True)
    broken.name = "fake:other"
    for _ in range(2):
        s, kept = library.summary("R1", broken, broken)
        assert not kept and not s.reviewed and s.points


def test_the_api_offers_summaries_and_references(folder):
    llm = Writer(("It was tested to 40 kN.", [1]))
    passages = load(folder)
    app = create_app(
        lambda: Answerer(KeywordSearch(passages), llm, reviewer=llm),
        lambda: Library(folder, passages),
    )
    with TestClient(app) as client:
        assert [d["doc_id"] for d in client.get("/documents?q=std-5001").json()] == ["S1"]
        body = client.post("/documents/R1/summary").json()
        assert body["points"][0]["pages"] == [1] and body["reviewed"] and not body["kept"]
        assert client.post("/documents/R1/summary").json()["kept"]
        assert client.post("/documents/none/summary").status_code == 404
        assert client.post("/documents/SCAN/summary").status_code == 422
        refs = client.get("/documents/R1/references").json()
        assert [c["doc_id"] for c in refs["cites"]] == ["S1"] and refs["cited_by"] == []
        refs = client.get("/documents/S1/references").json()
        assert refs["cited_by"][0]["places"][0]["url"] == "https://x.test/R1"
        assert client.get("/references?number=NASA-STD-5001").json()[0]["doc_id"] == "R1"


def test_references_that_were_not_extracted_are_not_reported_as_none(folder):
    (folder / "references.jsonl").unlink()
    app = create_app(lambda: None, lambda: Library(folder, []))
    with TestClient(app) as client:
        assert client.get("/documents/R1/references").status_code == 503
