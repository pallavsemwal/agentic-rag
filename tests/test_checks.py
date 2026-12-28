import json

import pytest

from agentic_rag.evaluation import checks as runner
from agentic_rag.llm import LLMError, Reply
from agentic_rag.rag.answer import COMPLETE, SYSTEM, Answerer, Draft
from agentic_rag.rag.checks import claims, missing_items, quantities, unsupported_numbers
from agentic_rag.rag.passages import Passage
from agentic_rag.rag.review import Checklist, Fact, Review


def passage(text: str, document: str = "NASA-STD-5001 Revision A: Factors of safety") -> Passage:
    return Passage("d/c1", "d", document, ["4 Rules"], text, 3, 3, "https://example.test")


def test_claims_keep_decimals_and_abbreviations_whole():
    assert claims("The limit is 2.5 mm. See No. 4 vs. No. 5. Rev. A agrees!") == [
        "The limit is 2.5 mm.",
        "See No. 4 vs. No. 5.",
        "Rev. A agrees!",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$2,952 million", [(2952, "")]),
        ("17–19 days", [(17, ""), (19, "days")]),
        ("at −55 °C", [(-55, "°c")]),
        ("a 10-percent margin", [(10, "percent")]),
        ("12 × 10⁻⁶ per K", [(12e-6, "")]),
        (r"$12 \times 10^{-6} \text{ K}^{-1}$", [(12e-6, "k")]),
        ("H4RG-20663 in Table 4 [2], (1, 3)", []),
        ("NASA-STD-5019 page 12 and Change 3", []),
    ],
)
def test_quantities(text, expected):
    found = [(q.value, q.unit) for q in quantities(text)]
    assert [u for _, u in found] == [u for _, u in expected]
    assert [v for v, _ in found] == pytest.approx([v for v, _ in expected])


@pytest.mark.parametrize(
    ("claim", "source"),
    [
        ("0.5 mm", "a gap of 500 µm"),  # converted
        ("29.5 krad", "after 29.46 krad(Si)"),  # rounded
        ("80 percent", "fell by 80%"),
        ("2.5 milliohms", "Resistance, mΩ\n2.5"),  # table cell without a unit
        ("14 × 10⁻⁶/°C", "Expansion ×10–6/°C\nInconel 718 14"),  # power in the table heading
        ("Section 4.2 asks for 3 dB", "a 3 dB margin"),
        ("12 10^-6/K^-1", "CTE 12 × 10⁻⁶ /K"),
        (r"12 $\times 10^{-6} / \text{K}^{-1}$", "CTE 12 × 10⁻⁶ /K"),
        (r"14 $\times 10^{-6}/^\circ\text{C}$", "Expansion ×10–6/°C\nInconel 718 14"),
    ],
)
def test_supported_numbers(claim, source):
    assert unsupported_numbers(claim, "", [passage(source)]) == []


@pytest.mark.parametrize(
    ("claim", "source"),
    [
        ("3.5 mm", "a gap of 2.5 mm"),
        ("2.5 mm", "a gap of 2.5 inches"),
        ("2.5 mm", "a load of 2.5 kg"),
        ("3 dB", "a value of 2.96 dB"),  # one digit is too coarse to be called rounding
        ("1.4", "1.45 and 11.4"),
    ],
)
def test_unsupported_numbers(claim, source):
    assert len(unsupported_numbers(claim, "", [passage(source)])) == 1


def test_numbers_of_the_question_may_be_repeated():
    assert unsupported_numbers("At 100 krad it passed.", "Did it pass at 100 krad?", []) == []


def test_missing_items():
    p = passage("The H4RG 20663 detector was tested.")
    assert missing_items("Does H4RG-20663 meet NASA-STD-5001A?", [p]) == []
    assert missing_items("Does H4RG-22555 pass?", [p]) == ["H4RG-22555"]
    assert missing_items("What does Revision A of NASA-STD-5001 say?", [p]) == []
    assert missing_items("What does Revision D of NASA-STD-5001 say?", [p]) == ["Revision D"]


def test_runner_checks_given_answers_and_continues(tmp_path, monkeypatch):
    row = {"id": "a", "answered": True, "correct": False, "question": "How wide?"}
    row |= {"answer": "It is 9 mm.", "cited": ["d/c1"], "given": ["d/c1"]}
    run = tmp_path / "run.jsonl"
    run.write_text("\n".join(json.dumps(r) for r in [row, row | {"id": "b", "answered": False}]))
    monkeypatch.setattr(runner, "load", lambda _: [passage("It is 2 mm.")])
    argv = ["rag-checks", str(run), "--with", "code", "--out", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    runner.main()
    first = (tmp_path / "run.code.jsonl").read_text()
    result = json.loads(first)
    assert (result["id"], result["numbers"]) == ("a", ["9 mm"])
    runner.main()
    assert (tmp_path / "run.code.jsonl").read_text() == first


class Model:
    """Writes one answer, or reviews it, as told."""

    name = "fake"

    def __init__(self, output):
        self.output = output

    def generate(self, system, user, schema):
        if isinstance(self.output, LLMError):
            raise self.output
        return Reply(self.output, "fake", 1, 1, 0.1)


def ask(text, reviewer=None, answered=True, checklist=False):
    draft = Draft(citations=[1], answer=text, answered=answered, verdict="not applicable")
    answerer = Answerer(None, Model(draft), reviewer=reviewer, checklist=checklist)
    return answerer.ask_over("How wide is H4RG-1?", [passage("H4RG-1 is 2 mm wide.")])


def reviewed(problem):
    return Model(Review(asked="", found="", problem=problem, confidence=50))


def test_answers_with_problems_are_not_supported():
    assert ask("It is 2 mm.").supported
    assert ask("It is 9 mm.").problems == ["not in the cited passages: 9 mm"]
    assert not ask("It is 9 mm.").supported
    assert ask("It is 2 mm.", reviewed("none")).supported
    assert ask("It is 2 mm.", reviewed("wrong subject")).problems == ["review: wrong subject"]


def test_an_answer_whose_review_failed_is_not_supported():
    assert ask("It is 2 mm.", Model(LLMError("down"))).problems == ["review failed"]


def test_declined_answers_are_not_checked():
    assert ask("Nothing about 9 mm.", reviewed("incomplete"), answered=False).problems == []


def test_the_checklist_names_each_missing_fact():
    def fact(name, status):
        return Fact(fact=name, passages="", answer="", status=status)

    good = Model(Checklist(facts=[fact("width", "given")], unsupported=[]))
    assert ask("It is 2 mm.", good, checklist=True).supported
    facts = [fact("width", "given"), fact("height", "missing"), fact("unit", "wrong")]
    bad = Model(Checklist(facts=facts, unsupported=["It is blue."]))
    assert ask("It is 2 mm.", bad, checklist=True).problems == [
        "review: missing: height",
        "review: wrong: unit",
        "review: not in passages: It is blue.",
    ]


def test_the_complete_prompt_replaces_the_limit_on_sentences():
    assert "one to three sentences" in SYSTEM and "one to three sentences" not in COMPLETE
    assert "Give every condition" in COMPLETE
