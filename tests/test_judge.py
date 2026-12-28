import pytest

from agentic_rag.evaluation.judge import Fact, Judgement, agreement, right


def judged(*statuses, declined=False):
    facts = [Fact(fact=str(i), status=s) for i, s in enumerate(statuses)]
    return Judgement(declined=declined, facts=facts, statements=[], reference="good", reason="")


@pytest.mark.parametrize(
    ("statuses", "mark"),
    [
        (["stated", "stated"], "Yes"),
        (["stated", "missing"], "Partly"),
        (["stated", "distorted"], "Partly"),
        (["stated", "contradicted"], "No"),
        (["missing"], "No"),
        ([], "No"),
    ],
)
def test_the_mark_follows_from_the_facts(statuses, mark):
    assert right(judged(*statuses), answerable=True) == mark


def test_declining_is_right_only_when_the_documents_hold_no_answer():
    assert right(judged(declined=True), answerable=False) == "Yes"
    assert right(judged("stated"), answerable=False) == "No"
    assert right(judged("stated"), answerable=False, answered=False) == "Yes"
    assert right(judged("stated", declined=True), answerable=True) == "No"


def test_agreement_leaves_out_what_the_person_was_not_sure_about():
    rows = [{"id": i, "right": m} for i, m in zip("abcd", ["Yes", "Yes", "Partly", "No"])]
    rows.append({"id": "e", "error": "no reply"})
    labels = {"a": "Yes", "b": "Partly", "c": "No", "d": "Not sure", "e": "Yes"}
    found = agreement(rows, labels)
    assert found["answers"] == 3
    assert (found["same_mark"], found["same_yes_or_not"]) == (1, 2)
    assert (found["person_not_yes"], found["of_these_caught"]) == (2, 1)
