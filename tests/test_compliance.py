from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.compliance import UnknownUnit, convert
from agentic_rag.compliance.check import (
    Conclusion,
    Extraction,
    Judgement,
    Requirement,
    Result,
    check_twice,
    compare,
)
from agentic_rag.llm import Reply
from agentic_rag.rag.passages import Passage

PASSAGES = [
    Passage("s", "s", "Standard", [], "The pressure shall not exceed 3 mmHg.", 1, 1, ""),
    Passage("r", "r", "Report", [], "The pressure was 0.39 kPa. The unit passed.", 1, 1, ""),
]


def need(**changes):
    values = {
        "passage": 1,
        "quote": "shall not exceed 3 mmHg",
        "lower": None,
        "upper": 3,
        "lower_allowed": True,
        "upper_allowed": True,
        "unit": "mmHg",
        "difference": False,
    }
    return Requirement(**values | changes)


def got(low, unit, high=None, **changes):
    values = {
        "passage": 2,
        "quote": "The pressure was 0.39 kPa",
        "low": low,
        "high": high if high is not None else low,
        "unit": unit,
    }
    return Result(**values | changes)


def extraction(requirement, result, same=True, conclusion=None):
    return Extraction(
        requirement=requirement, result=result, same_thing=same, conclusion=conclusion, missing=""
    )


def verdict(*args, **kwargs):
    return compare(extraction(*args, **kwargs), PASSAGES).verdict


@pytest.mark.parametrize(
    ("value", "unit", "to", "expected"),
    [
        (3, "mm Hg", "kPa", 0.39997),
        (5, "psia", "kPa", 34.474),
        (13.5, "psi/min", "kPa/min", 93.079),
        (25, "km/hr", "m/s", 6.9444),
        (2.5, "milliohms", "Ω", 0.0025),
        (-31, "°C", "° F", -23.8),
        (5, "%", "ppm", 50_000),
        (3.25, "hours", "min", 195),
        (0.4, "mm", "µm", 400),
        (105, "dBA", "dBA", 105),
    ],
)
def test_units_as_reports_write_them(value, unit, to, expected):
    assert convert(value, unit, to) == pytest.approx(expected, rel=1e-4)


def test_a_temperature_margin_is_not_a_reading():
    assert convert(10, "°C", "°F") == pytest.approx(50)
    assert convert(10, "°C", "°F", difference=True) == pytest.approx(18)


@pytest.mark.parametrize(("unit", "to"), [("dB", "dBA"), ("kg", "m"), ("blorps", "m"), ("", "m")])
def test_units_that_do_not_compare_are_refused(unit, to):
    with pytest.raises(UnknownUnit):
        convert(1, unit, to)


def test_code_compares_after_conversion():
    assert verdict(need(), got(0.39, "kPa")) == "meets"
    assert verdict(need(), got(0.41, "kPa")) == "does not meet"
    assert verdict(need(lower=2.5, upper=None), got(0.39, "kPa")) == "meets"


def test_the_limit_itself():
    assert verdict(need(), got(3, "mmHg")) == "meets"
    assert verdict(need(upper_allowed=False), got(3, "mmHg")) == "does not meet"
    margin = need(lower=10, upper=None, unit="°C", difference=True)
    assert verdict(margin, got(18, "°F")) == "meets"


def test_the_worst_end_of_a_range_decides():
    assert verdict(need(), got(2, "mmHg", 3.5)) == "does not meet"
    assert verdict(need(lower=1), got(0.5, "mmHg", 2)) == "does not meet"


def test_missing_or_other_evidence_is_never_a_pass():
    assert verdict(None, got(1, "mmHg")) == "insufficient evidence"
    assert verdict(need(), None) == "insufficient evidence"
    assert verdict(need(), got(1, "mmHg"), same=False) == "insufficient evidence"
    assert verdict(need(), got(1, "kg")) == "insufficient evidence"
    invented = got(1, "mmHg", quote="The pressure was 1 mmHg")
    assert verdict(need(), invented) == "insufficient evidence"


PASSED = Conclusion(passage=2, quote="The unit passed", outcome="within limits")


def test_without_numbers_the_reports_conclusion_counts():
    assert verdict(None, None, conclusion=PASSED) == "meets"
    failed = PASSED.model_copy(update={"outcome": "outside limits"})
    assert verdict(need(upper=None), None, conclusion=failed) == "does not meet"
    invented = PASSED.model_copy(update={"quote": "The unit was excellent"})
    assert verdict(None, None, conclusion=invented) == "insufficient evidence"


def test_numbers_win_over_the_reports_conclusion():
    finding = compare(extraction(need(), got(9, "mmHg"), conclusion=PASSED), PASSAGES)
    assert finding.verdict == "does not meet" and finding.warnings


def test_a_quote_may_skip_words_but_not_add_any():
    skipped = got(0.39, "kPa", quote="The pressure [...] 0.39 kPa")
    assert verdict(need(), skipped) == "meets"
    added = got(0.39, "kPa", quote="The pressure ... 0.38 kPa")
    assert verdict(need(), added) == "insufficient evidence"


class Model:
    name = "fake"

    def __init__(self, judged):
        self.judged = judged

    def generate(self, system, user, schema):
        if schema is Judgement:
            output = Judgement(reason="as read", verdict=self.judged)
        else:
            output = extraction(need(passage=2), got(0.39, "kPa", passage=1))
        return Reply(output=output, model="fake", seconds=0, input_tokens=0, output_tokens=0)


def test_a_verdict_needs_both_ways_to_agree():
    report_first = PASSAGES[::-1]
    assert check_twice(Model("meets"), "?", report_first).verdict == "meets"
    differ = check_twice(Model("does not meet"), "?", report_first)
    assert differ.verdict == "needs a person" and "as read" in differ.reason


def test_api_checks_a_submitted_report():
    class Search:
        name = "fixed"

        def search(self, query, k):
            return PASSAGES[:1]

    build = lambda: SimpleNamespace(search=Search(), llm=Model("meets"))  # noqa: E731
    with TestClient(create_app(build)) as client:
        body = {"question": "Does the pressure meet the limit?", "report": PASSAGES[1].text}
        reply = client.post("/check", json=body).json()
    assert reply["verdict"] == "meets"
    assert [p["document"] for p in reply["passages"]] == ["Standard"]


def test_synthetic_labels_follow_from_the_limits():
    from agentic_rag.compliance.synthetic import SUBJECTS, cases

    by_id = {c["id"]: c for c in cases()}
    assert len(by_id) == 100
    for s in SUBJECTS:  # the units case again, this time with the converter under test
        unit, ok, bad, wanted = s.other
        unit = "fraction" if unit == "as a fraction" else unit
        value = convert(ok if wanted == "pass" else bad, unit, s.unit, s.id == "dew-margin")
        assert by_id[f"{s.id}-units"]["verdict"] == wanted
        assert ((value - s.limit) * s.sign > 0) == (wanted == "pass"), s.id
    assert all("SYNTHETIC" in c["report"] for c in by_id.values())


def test_runner_scores_each_set_apart(tmp_path, monkeypatch):
    import json

    from agentic_rag.compliance.check import Judgement
    from agentic_rag.evaluation import compliance as runner
    from agentic_rag.llm import Reply
    from agentic_rag.rag.revisions import Register

    case = {
        "id": "c",
        "set": "real",
        "kind": "added",
        "question": "Does it meet the limit?",
        "evidence": [{"doc_id": "s", "page": 1, "quote": "shall not exceed 3 mmHg"}],
        "report": PASSAGES[1].text,
        "verdict": "pass",
    }
    (tmp_path / "real.jsonl").write_text(json.dumps(case))

    class Model:
        name = "fake"

        def generate(self, system, user, schema):
            if schema is Judgement:
                output = Judgement(reason="", verdict="does not meet")
            else:
                quotes = {"passage": 2}, {"passage": 1}
                output = Extraction(
                    requirement=need(**quotes[0]),
                    result=got(0.39, "kPa", **quotes[1]),
                    same_thing=True,
                    conclusion=None,
                    missing="",
                )
            return Reply(output, "fake", 10, 5, 0.1)

    monkeypatch.setattr(runner, "load", lambda _: PASSAGES[:1])
    monkeypatch.setattr(runner, "connect", lambda _: Model())
    monkeypatch.setattr(runner.Register, "load", lambda _: Register([]))
    argv = ["x", "--model", "m", "--cases", str(tmp_path), "--sets", "real"]
    monkeypatch.setattr("sys.argv", [*argv, "--out", str(tmp_path / "out")])
    runner.main()
    code, direct = (
        json.loads((tmp_path / f"out/given-{w}-1.summary.json").read_text())["real"]
        for w in ("code", "direct")
    )
    assert (code["right"], direct["right"]) == (1, 0)
