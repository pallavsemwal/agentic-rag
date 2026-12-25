import numpy as np
import pytest

from agentic_rag.evaluation.coverage import auroc, error_at, held_out

RIGHT = np.array([True, True, False, True, False])


def test_auroc():
    assert auroc(np.array([5, 4, 1, 3, 2]), RIGHT) == 1
    assert auroc(np.array([1, 2, 5, 3, 4]), RIGHT) == 0
    assert auroc(np.ones(5), RIGHT) == 0.5


def test_error_at_share():
    scores = np.array([5, 4, 1, 3, 2])
    assert error_at(scores, RIGHT, 1) == pytest.approx(0.4)
    assert error_at(scores, RIGHT, 0.6) == 0
    assert error_at(scores, RIGHT, 0.8) == pytest.approx(0.25)
    # A score that says nothing leaves the error as it is, at any share.
    assert error_at(np.zeros(5), RIGHT, 0.6) == pytest.approx(0.4)


def test_threshold_comes_from_other_questions():
    scores = np.array([0.9, 0.8, 0.1, 0.7, 0.2])
    given = held_out(scores, RIGHT, np.array(["a", "b", "c", "d", "e"]), keep=1)
    # "d" is the worst right answer. The others set the threshold at 0.8, so it is lost.
    assert given.tolist() == [True, True, False, False, False]
