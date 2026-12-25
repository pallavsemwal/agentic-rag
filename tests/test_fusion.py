import pytest

from agentic_rag.search.fusion import reciprocal_rank_fusion, rerank, weighted_sum

KEYWORD = [("a", 9.0), ("b", 5.0), ("c", 1.0)]
MEANING = [("c", 0.8), ("b", 0.7), ("d", 0.6)]


def test_rrf_adds_reciprocal_ranks():
    fused = dict(reciprocal_rank_fusion([KEYWORD, MEANING], k=60))
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)


def test_small_k_prefers_a_first_place_and_large_k_prefers_agreement():
    runs = [[("x", 1.0), ("y", 0.5)], [("z", 1.0), ("y", 0.5)]]
    assert reciprocal_rank_fusion(runs, k=0.0)[-1][0] != "x"
    assert reciprocal_rank_fusion(runs, k=60)[0][0] == "y"


def test_weighted_sum_scales_each_list_first():
    fused = dict(weighted_sum([KEYWORD, MEANING], [0.5, 0.5]))
    assert fused == pytest.approx({"a": 0.5, "b": 0.25 + 0.25, "c": 0.5, "d": 0.0})
    assert weighted_sum([KEYWORD, []], [1, 1])[0][0] == "a"


def test_rerank_touches_only_the_top():
    assert [d for d, _ in rerank(KEYWORD, {"a": 0, "b": 1}, 2)] == ["b", "a", "c"]
