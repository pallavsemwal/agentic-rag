from collections import Counter

from agentic_rag.evaluation.sample import draw


def test_half_are_wrong_and_questions_are_spread():
    rows = [
        {"id": f"q{n % 5}", "answer": f"{n}", "answered": n != 0, "correct": n % 3 != 0}
        for n in range(30)
    ]
    chosen = draw(rows + rows, 10)
    assert len({r["answer"] for r in chosen}) == 10
    assert sum(r["correct"] for r in chosen) == 5
    assert all(r["answered"] for r in chosen)
    assert set(Counter(r["id"] for r in chosen).values()) == {2}
    assert draw(rows, 10) == draw(rows, 10)
