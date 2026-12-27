import numpy as np
import pytest

from agentic_rag.evaluation.agreement import compare, kappa


def test_kappa():
    a = np.array([True] * 25 + [False] * 25)
    assert kappa(a, a) == 1
    # 35 of 50 agree where chance gives 25.
    b = np.array([True] * 20 + [False] * 5 + [True] * 10 + [False] * 15)
    assert kappa(a, b) == pytest.approx(0.4)
    assert np.isnan(kappa(np.ones(3, bool), np.ones(3, bool)))


def test_compare_counts_each_kind_of_disagreement():
    judge, person = np.array([True, False, False, True]), np.array([True, False, True, False])
    r = compare("x", judge, person, np.arange(4))
    assert (r["agree"], r["both_wrong"]) == (2, 1)
    assert (r["only_judge_says_wrong"], r["only_person_says_wrong"]) == (1, 1)
