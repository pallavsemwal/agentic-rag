"""Which score tells wrong answers from right ones, and what does declining cost?

    rag-coverage <run.jsonl> ... --checks data/runs/checks

Every score is oriented so that higher means more trustworthy. For each one:

    AUROC            chance that a right answer scores above a wrong one (0.5 is a coin toss)
    error at share   share of wrong answers among the best-scored 90%, 80% ... of all answers
    held out         the threshold keeps `--keep` of the right answers of the other questions,
                     and is then applied to this question, so no question sets its own threshold

Answers to the same question are not independent, so intervals resample questions.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

SHARES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def auroc(scores: np.ndarray, right: np.ndarray) -> float:
    """Ties count half."""
    good, bad = scores[right], scores[~right]
    if not len(good) or not len(bad):
        return float("nan")
    difference = good[:, None] - bad[None, :]
    return float((difference > 0).mean() + (difference == 0).mean() / 2)


def error_at(scores: np.ndarray, right: np.ndarray, share: float) -> float:
    """Expected error among the best `share` of answers, with ties broken at random."""
    take = max(1, round(share * len(scores)))
    cut = np.sort(scores)[::-1][take - 1]
    above, tied = scores > cut, scores == cut
    wrong = (~right[above]).sum() + (take - above.sum()) * (~right[tied]).mean()
    return float(wrong / take)


def held_out(scores, right, groups, keep: float) -> np.ndarray:
    """True where the answer is given, with thresholds set on the other questions."""
    given = np.zeros(len(scores), bool)
    for group in np.unique(groups):
        here = groups == group
        threshold = np.quantile(scores[~here & right], 1 - keep, method="lower")
        given[here] = scores[here] >= threshold
    return given


def interval(measure: Callable, groups: np.ndarray, samples: int = 1000) -> tuple[float, float]:
    """95% interval of `measure(indices)`, resampling whole questions."""
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = [
        measure(np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))]))
        for _ in range(samples)
    ]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def read(path: Path) -> dict[str, dict]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {r["id"]: r for r in map(json.loads, lines) if "error" not in r}


def signals(run: Path, checks: Path) -> dict[str, dict[str, float]]:
    """Every score of every given answer of a run, from the files that rag-checks wrote."""
    found: dict[str, dict[str, float]] = defaultdict(dict)
    for path in sorted(checks.glob(f"{run.stem}.*.jsonl")):
        kind = path.name.removeprefix(f"{run.stem}.").removesuffix(".jsonl")
        for i, r in read(path).items():
            if kind == "code":
                found[i]["numbers"] = -float(bool(r["numbers"]))
                found[i]["items"] = -float(bool(r["items"]))
            elif kind == "minicheck":
                support = [s for _, s in r["claims"]] or [0.0]
                found[i]["minicheck, weakest claim"] = min(support)
                found[i]["minicheck, mean"] = float(np.mean(support))
            elif kind == "lettucedetect":
                support = [s for *_, s in r["tokens"]] or [0.0]
                found[i]["lettucedetect, weakest token"] = min(support)
                found[i]["lettucedetect, mean"] = float(np.mean(support))
            else:
                found[i][f"{kind}, confidence"] = float(r["confidence"])
                found[i][f"{kind}, no problem"] = float(r["problem"] == "none")
    return found


def report(scores: np.ndarray, right: np.ndarray, groups: np.ndarray, keep: float) -> dict:
    given = held_out(scores, right, groups, keep)
    low, high = interval(lambda i: auroc(scores[i], right[i]), groups)
    return {
        "answers": len(scores),
        "wrong": int((~right).sum()),
        "auroc": round(auroc(scores, right), 3),
        "auroc_interval": [round(low, 3), round(high, 3)],
        "error_at_share": {str(s): round(error_at(scores, right, s), 3) for s in SHARES},
        "held_out": {
            "wrong_removed": round(float((~given & ~right).sum() / max(1, (~right).sum())), 3),
            "right_lost": round(float((~given & right).sum() / right.sum()), 3),
            "error": round(float((given & ~right).sum() / max(1, given.sum())), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--checks", type=Path, default=Path("data/runs/checks"))
    parser.add_argument("--rerank", type=Path, help="reranker scores, for the hybrid runs")
    parser.add_argument("--keep", type=float, default=0.95, help="right answers to keep")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rerank = json.loads(args.rerank.read_text())["scores"] if args.rerank else {}

    columns: dict[str, list[tuple[float, bool, str]]] = defaultdict(list)
    for run in args.runs:
        scored = signals(run, args.checks)
        for i, row in read(run).items():
            if not row["answered"]:
                continue
            if best := [rerank[i][c] for c in row["given"] if c in rerank.get(i, {})]:
                scored[i]["reranker, best passage"] = max(best)
            for name, value in scored[i].items():
                columns[name].append((value, row["correct"], i))
    results = {}
    for name, rows in columns.items():
        scores, right, groups = (np.array(c) for c in zip(*rows, strict=True))
        r = results[name] = report(scores, right.astype(bool), groups, args.keep)
        shares = "  ".join(f"{e:.1%}" for e in r["error_at_share"].values())
        print(
            f"{name:42} {r['wrong']:3}/{r['answers']:<4} AUROC {r['auroc']:.2f} "
            f"{r['auroc_interval']}  errors at {shares}  held out {r['held_out']}"
        )
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
