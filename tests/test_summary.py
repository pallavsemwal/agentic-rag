from agentic_rag.evaluation.summaries import row
from agentic_rag.llm import Reply
from agentic_rag.rag.passages import Passage
from agentic_rag.rag.summary import MERGE, Point, Points, SinglePrompt, Summariser, spread


def passage(doc_id: str, n: int, text: str) -> Passage:
    return Passage(f"{doc_id}/c{n}", doc_id, doc_id, [], text, 1, 1, "https://example.test")


A = [passage("STD-1__0", n, f"The margin is {n + 2} dB.") for n in range(4)]
OLD = passage("STD-1__1", 0, "The margin is 9 dB.")
B = passage("REPORT__0", 0, "The test used 7 dB.")


def test_spread_limits_passages_and_takes_one_revision():
    groups = spread([A[0], OLD, A[1], B, A[2], A[3]], documents=2, per_document=3)
    assert groups == [A[:3], [B]]
    assert spread([A[0], B], documents=1, per_document=3) == [[A[0]]]


class Search:
    name = "fixed"

    def search(self, query, k):
        return [A[0], B]


class Writer:
    name = "fake"

    def __init__(self, merged):
        self.merged, self.prompts = merged, []

    def generate(self, system, user, schema):
        self.prompts.append(user)
        points = self.merged if system == MERGE else [Point(citations=[1], text="A note.")]
        return Reply(Points(points=points), "fake", 1, 1, 1.0)


def test_points_are_kept_only_if_they_pass_every_check():
    llm = Writer(
        [
            Point(citations=[1, 2], text="Margins are 2 dB and 7 dB."),
            Point(citations=[1], text="The test used 7 dB."),  # cites the wrong document
            Point(citations=[9], text="No such note."),
            Point(citations=[2], text="It failed."),
        ]
    )
    support = {"Margins are 2 dB and 7 dB.": 0.9, "It failed.": 0.1}
    summary = Summariser(Search(), llm, lambda text, _: support[text]).summarise("margins")
    assert [(p.text, p.passages) for p in summary.points] == [
        ("Margins are 2 dB and 7 dB.", [A[0], B])
    ]
    assert [reason for _, reason in summary.dropped] == [
        "no valid citation",
        "not in the cited passages: 7 dB",
        "support 0.10",
    ]
    assert summary.calls == 3
    assert "REPORT__0" not in llm.prompts[0]  # one document at a time


def test_a_single_prompt_gets_every_document_and_the_same_checks():
    llm = Writer([])
    llm.generate = lambda system, user, schema: Reply(
        Points(
            points=[Point(citations=[1, 2], text="2 dB, 7 dB"), Point(citations=[1], text="7 dB")]
        ),
        *(user, 1, 1, 1.0),
    )
    r = row("single", "fake", SinglePrompt(Search(), llm).summarise("margins"))
    assert (r["documents_cited"], r["points_from_several"], len(r["dropped"])) == (2, 1, 1)
