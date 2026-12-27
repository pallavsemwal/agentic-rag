import numpy as np

from agentic_rag.rag.hybrid import HybridSearch
from agentic_rag.rag.passages import KeywordSearch, Passage
from agentic_rag.rag.revisions import Edition, Register, RevisionSearch, plain

EDITIONS = [
    Edition("glass0", "NASA-STD-5018", "Revision A", "2011-08-12", True, False),
    Edition("glass1", "NASA-STD-5018", "Baseline", "2006-01-01", False, False),
    Edition("b0", "NASA-STD-5001", "Revision B with Change 3", "2014-08-06", True, False),
    Edition("b1", "NASA-STD-5001", "Revision B", "2014-08-06", False, False),
    Edition("a", "NASA-STD-5001", "Revision A", "2008-08-05", False, False),
    Edition("base", "NASA-STD-5001", "Baseline", "1996-06-21", False, False),
    Edition("v1", "NASA-STD-3001_VOL_1", "Revision C", "2023-09-15", True, False),
    Edition("v2", "NASA-STD-3001_VOL_2", "Revision F", "2026-07-14", True, False),
    Edition("draft", "NASA-STD-3001_VOL_2", "Revision G (draft)", "", False, True),
]
REGISTER = Register(EDITIONS)


def passage(doc_id, text):
    return Passage(f"{doc_id}-1", doc_id, f"Doc {doc_id}", [], text, 1, 1, "https://example.test")


PASSAGES = [passage(e.doc_id, f"factor of safety {i}") for i, e in enumerate(EDITIONS)]
PASSAGES.append(passage("report", "factor of safety per NASA-STD-5001 used in the report"))


def left(query):
    """What each search of a query still sees of the standards."""
    everything = {e.doc_id for e in EDITIONS}
    return [sorted(everything - scope) for scope in REGISTER.scopes(query)]


def test_numbers_are_compared_without_punctuation():
    assert plain("NASA-STD-3001_VOL_2") == "std3001v2"
    assert plain("NASA-STD-8719.14") == plain("NASA-STD-871914")
    assert plain("NASA-HDBK-4001A") == "hdbk4001"


def test_no_revision_named_means_current_only():
    current = ["b0", "glass0", "v1", "v2"]
    assert left("What is the factor of safety in NASA-STD-5001?") == [current]
    assert left("What is the factor of safety for glass?") == [current]


def test_a_named_revision_replaces_the_current_one_of_that_standard_only():
    expected = [["a", "glass0", "v1", "v2"]]
    assert left("What does NASA-STD-5001A say?") == expected
    assert left("What does Revision A of NASA-STD-5001 say?") == expected
    assert left("What did NASA-STD-5001 require in 2008?") == expected
    assert left("What did the original NASA-STD-5001 require?")[0][0] == "base"
    assert left("NASA-STD-5001B")[0][0] == "b0"  # with its last change


def test_a_comparison_searches_each_side():
    sides = left("What changed in NASA-STD-5001 between Revision A and Revision B?")
    assert [("a" in s, "b0" in s) for s in sides] == [(True, False), (False, True)]
    assert len(left("What did the original NASA-STD-5001 require, and what is it now?")) == 2


def test_history_questions_see_everything():
    assert len(left("Which earlier values did NASA-STD-5001 have?")[0]) == len(EDITIONS)


def test_an_unknown_revision_falls_back_to_the_current_one():
    assert "b0" in left("What does Revision D of NASA-STD-5001 say?")[0]


def test_passages_say_whether_they_are_current():
    search = RevisionSearch(KeywordSearch(PASSAGES), REGISTER, leave_out=False)
    headings = {p.doc_id: p.heading for p in search.search("factor of safety", 20)}
    assert "[superseded, the current one is Revision B with Change 3]" in headings["a"]
    assert "[current]" in headings["b0"] and "[" not in headings["report"]
    assert "draft" in headings["draft"]


def test_the_history_is_added_for_the_standard_that_a_report_names():
    search = RevisionSearch(KeywordSearch(PASSAGES), REGISTER).with_titles(PASSAGES)
    found = search.search(
        "Which standard is used in the report, and what is its current revision?", 3
    )
    assert [p.doc_id for p in found] == ["report", "b0"]
    assert "Revision B with Change 3: approved 2014-08-06, CURRENT" in found[-1].text
    assert "history" not in " ".join(p.text for p in search.search("What factor of safety?", 3))


class Fake:
    name = "fake"

    def queries(self, texts):
        return np.ones((1, 2))

    def score(self, pairs):
        return [1.0] * len(pairs)


def test_hybrid_search_leaves_documents_out_before_ranking():
    search = HybridSearch(PASSAGES, np.ones((len(PASSAGES), 2)), Fake(), Fake(), depth=3)
    without = frozenset(e.doc_id for e in EDITIONS)
    assert [p.doc_id for p in search.search("factor", 8, without)] == ["report"]
    assert search.search("factor", 8, without | {"report"}) == []
