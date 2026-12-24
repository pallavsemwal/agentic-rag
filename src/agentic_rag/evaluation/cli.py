"""Run BM25 on a benchmark and log the result to MLflow."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ..search.bm25 import BM25
from . import benchmarks, metrics

WANTED = [("ndcg", 10), ("mrr", 10), ("recall", 10), ("recall", 50), ("precision", 10)]
PUBLISHED = {"scifact": 0.665, "stella": 0.659}  # BM25 nDCG@10


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-eval")
    parser.add_argument("benchmark", choices=["scifact", "stella", "stella-small"])
    parser.add_argument("--data", type=Path, default=Path("data/bench"))
    parser.add_argument("--k1", type=float, default=0.9)
    parser.add_argument("--b", type=float, default=0.4)
    parser.add_argument("--min-ndcg", type=float, help="exit with an error below this score")
    args = parser.parse_args()

    if args.benchmark == "scifact":
        bench = benchmarks.load_scifact(args.data / "scifact")
    else:
        every = 8 if args.benchmark == "stella-small" else 1
        bench = benchmarks.load_stella(args.data / "stella", every)
    started = time.perf_counter()
    index = BM25(args.k1, args.b).fit(bench.ids, bench.texts)
    indexed = time.perf_counter() - started
    run, times = {}, []
    for query, text in bench.queries.items():
        began = time.perf_counter()
        run[query] = [d for d, _ in index.search(text, 50)]
        times.append(1000 * (time.perf_counter() - began))
    scores = metrics.evaluate(run, bench.qrels, WANTED)
    if args.benchmark.startswith("stella"):
        for kind in ("TCQ", "TAQ"):  # term named, term only described
            part = {q: g for q, g in bench.qrels.items() if q.startswith(kind)}
            scores[f"ndcg@10_{kind}"] = metrics.evaluate(run, part, [("ndcg", 10)])["ndcg@10"]
    scores |= {"index_seconds": indexed, "search_ms_p95": float(np.percentile(times, 95))}
    params = {"system": "bm25", "k1": args.k1, "b": args.b, "documents": len(bench.ids)}
    published = PUBLISHED.get(args.benchmark)
    print(json.dumps({"benchmark": args.benchmark, **params, "published": published}))
    print(json.dumps({k: round(v, 4) for k, v in scores.items()}, indent=1))
    log(args.benchmark, params, scores)
    if args.min_ndcg is not None and scores["ndcg@10"] < args.min_ndcg:
        raise SystemExit(f"nDCG@10 {scores['ndcg@10']:.3f} is below {args.min_ndcg}")


def log(experiment: str, params: dict, scores: dict[str, float]) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment)
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in scores.items()})


if __name__ == "__main__":
    main()
