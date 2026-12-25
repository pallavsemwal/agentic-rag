from pathlib import Path

from agentic_rag.evaluation.questions import Evidence, Question, load, problems, relevant_chunks

QUESTIONS = Path(__file__).parents[1] / "eval" / "questions-60.jsonl"


def test_the_question_file_is_well_formed():
    questions = load(QUESTIONS)
    pages: dict = {}
    for q in questions:
        for e in q.evidence:
            page = pages.setdefault(e.doc_id, {})
            page[e.page] = page.get(e.page, "") + e.quote
    assert len(questions) == 60
    assert problems(questions, pages) == []


def test_problems_catch_a_wrong_page_and_a_missing_verdict():
    pages = {"a": {1: "The limit is 3 mmHg.", 2: "Nothing"}}
    wrong_page = Question("q1", "lookup", "?", "!", [Evidence("a", 2, "3 mmHg")], facts=[["3"]])
    no_verdict = Question("q2", "compliance", "?", "!", [Evidence("a", 1, "3 mmHg")], facts=[["3"]])
    assert len(problems([wrong_page, no_verdict], pages)) == 2


def test_evidence_is_found_in_whichever_chunk_holds_it():
    question = Question("q", "lookup", "?", "!", [Evidence("a", 2, "limit is 3 mmHg")])
    chunk = {"chunk_id": "c1", "doc_id": "a", "first_page": 1, "last_page": 2, "path": []}
    chunks = [
        chunk | {"text": "the limit\nis 3 mmHg"},
        chunk | {"chunk_id": "c2", "text": "no"},
        chunk | {"chunk_id": "c3", "doc_id": "b", "text": "limit is 3 mmHg"},
    ]
    assert relevant_chunks(question, chunks) == {"c1": 1}
