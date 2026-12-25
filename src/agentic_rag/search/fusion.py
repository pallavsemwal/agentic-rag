"""Combine ranked lists from different search methods."""

from collections import defaultdict
from collections.abc import Mapping, Sequence

Ranked = Sequence[tuple[str, float]]  # best first


def _sorted(scores: Mapping[str, float]) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def reciprocal_rank_fusion(runs: Sequence[Ranked], k: float = 60) -> list[tuple[str, float]]:
    """score(d) = sum over lists of 1 / (k + rank of d), with ranks from 1.

    Only ranks matter, so BM25 scores and cosines need no common scale. A small k favours a
    passage that is first in one list, a large k one that both lists hold.
    """
    total: dict[str, float] = defaultdict(float)
    for run in runs:
        for rank, (doc, _) in enumerate(run, 1):
            total[doc] += 1 / (k + rank)
    return _sorted(total)


def weighted_sum(runs: Sequence[Ranked], weights: Sequence[float]) -> list[tuple[str, float]]:
    """Scale each list to 0..1 over its own candidates, then add with weights.

    A passage missing from a list gets that list's lowest value, 0.
    """
    total: dict[str, float] = defaultdict(float)
    for run, weight in zip(runs, weights, strict=True):
        if not run:
            continue
        low, high = min(s for _, s in run), max(s for _, s in run)
        for doc, score in run:
            total[doc] += weight * ((score - low) / (high - low) if high > low else 1.0)
    return _sorted(total)


def rerank(run: Ranked, scores: Mapping[str, float], depth: int) -> list[tuple[str, float]]:
    """Reorder the first `depth` passages by `scores`; the rest keep their order below them."""
    head = _sorted({doc: scores[doc] for doc, _ in run[:depth]})
    return [*head, *run[depth:]]
