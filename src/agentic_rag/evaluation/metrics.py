"""Ranking metrics and a paired bootstrap, written out so every number can be explained."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

Qrels = Mapping[str, Mapping[str, int]]  # query -> {document: grade}
Run = Mapping[str, Sequence[str]]  # query -> documents, best first


def recall(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    relevant = {d for d, g in grades.items() if g > 0}
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    return sum(grades.get(d, 0) > 0 for d in ranked[:k]) / k


def reciprocal_rank(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    return next((1 / i for i, d in enumerate(ranked[:k], 1) if grades.get(d, 0) > 0), 0.0)


def ndcg(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    """Linear gain, log2 discount: the trec_eval definition that BEIR reports."""

    def dcg(gains):
        return sum(g / math.log2(i + 1) for i, g in enumerate(gains, 1))

    ideal = dcg(sorted((g for g in grades.values() if g > 0), reverse=True)[:k])
    return dcg(max(0, grades.get(d, 0)) for d in ranked[:k]) / ideal


METRICS = {"recall": recall, "precision": precision, "mrr": reciprocal_rank, "ndcg": ndcg}


def per_query(run: Run, qrels: Qrels, metric: str, k: int) -> dict[str, float]:
    """Score every judged query. A query missing from the run scores zero, never skipped."""
    score = METRICS[metric]
    judged = {q: g for q, g in qrels.items() if any(v > 0 for v in g.values())}
    return {q: score(run.get(q, ()), grades, k) for q, grades in judged.items()}


def evaluate(run: Run, qrels: Qrels, wanted: Sequence[tuple[str, int]]) -> dict[str, float]:
    return {
        f"{m}@{k}": float(np.mean(list(per_query(run, qrels, m, k).values()))) for m, k in wanted
    }


@dataclass(frozen=True)
class Comparison:
    difference: float
    low: float
    high: float

    @property
    def verdict(self) -> str:
        if self.low > 0:
            return "better"
        return "worse" if self.high < 0 else "tie"


def paired_bootstrap(
    new: Mapping[str, float],
    old: Mapping[str, float],
    groups: Mapping[str, str] | None = None,
    samples: int = 10_000,
    seed: int = 0,
) -> Comparison:
    """95% interval for mean(new - old), resampling queries.

    `groups` maps a query to a cluster. Queries written from the same passage are not
    independent, so whole clusters are resampled together.
    """
    if new.keys() != old.keys():
        raise ValueError("both systems must be scored on the same queries")
    totals: dict[str, list[float]] = {}
    for query in new:
        key = groups[query] if groups else query
        entry = totals.setdefault(key, [0.0, 0.0])
        entry[0] += new[query] - old[query]
        entry[1] += 1
    values = np.array(list(totals.values()))
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for start in range(0, samples, 500):
        stop = min(start + 500, samples)
        picks = rng.integers(0, len(values), (stop - start, len(values)))
        sums = values[picks].sum(axis=1)
        means[start:stop] = sums[:, 0] / sums[:, 1]
    low, high = np.percentile(means, [2.5, 97.5])
    observed = values[:, 0].sum() / values[:, 1].sum()
    return Comparison(float(observed), float(low), float(high))
