"""Compare search methods from saved rankings: rag-experiments <job folder>.

`neural.py` saves each method's ranked list and each reranker's scores, so every combination here is
computed in seconds, without a model.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..rag.passages import load
from ..search.fusion import reciprocal_rank_fusion, rerank, weighted_sum
from . import metrics
from .questions import Question, relevant_chunks
from .questions import load as load_questions

RRF_K = (0, 10, 30, 60, 100)
WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # of search by meaning
DEPTHS = (20, 50, 100)
EMBEDDERS = ("qwen3-embedding-0.6b", "bge-m3")
RERANKERS = ("qwen3-reranker-0.6b", "bge-reranker-v2-m3")
Run = dict[str, list[tuple[str, float]]]


@dataclass
class TestSet:
    name: str
    runs: dict[str, Run]
    reranked: dict[str, dict[str, dict[str, float]]]
    depth: int  # rerank scores exist for the first `depth` of every run
    qrels: dict[str, dict[str, int]]
    kinds: dict[str, str]
    # For each query, one set of chunks per piece of evidence. Any chunk of a set will do.
    evidence: dict[str, list[set[str]]]

    def per_query(self, run: Run, metric: str, k: int) -> dict[str, float]:
        ids = {q: [d for d, _ in run[q]] for q in self.qrels if q in run}
        if metric == "found":
            return {
                q: float(np.mean([bool(e & set(docs[:k])) for e in self.evidence[q]]))
                for q, docs in ids.items()
            }
        return metrics.per_query(ids, {q: self.qrels[q] for q in ids}, metric, k)


def open_set(folder: Path, qrels, kinds, evidence) -> TestSet:
    settings = json.loads((folder / "settings.json").read_text())
    runs = {"bm25": json.loads((folder / "bm25.json").read_text())}
    for name in EMBEDDERS:
        runs[name] = json.loads((folder / "out" / f"{name}.json").read_text())
    reranked = {
        name: json.loads((folder / "out" / f"{name}.json").read_text())["scores"]
        for name in RERANKERS
        if (folder / "out" / f"{name}.json").exists()
    }
    return TestSet(folder.name, runs, reranked, settings["depth"], qrels, kinds, evidence)


def open_questions(folder: Path, slice_dir: Path) -> TestSet:
    questions = [q for q in load_questions(Path("eval/questions-60.jsonl")) if q.evidence]
    chunks = defaultdict(list)
    for p in load(slice_dir):
        chunks[p.doc_id].append(asdict(p))
    qrels, evidence = {}, {}
    for q in questions:
        evidence[q.id] = [
            set(relevant_chunks(Question(q.id, q.type, "", "", [e]), chunks[e.doc_id]))
            for e in q.evidence
        ]
        qrels[q.id] = {c: 1 for group in evidence[q.id] for c in group}
    return open_set(folder, qrels, {q.id: q.type for q in questions}, evidence)


def open_stella(folder: Path, test: Path) -> TestSet:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for line in test.read_text(encoding="utf-8").splitlines()[1:]:
        query, doc, grade = line.split("\t")
        qrels[query][doc] = int(grade)
    kinds = {q: "term named" if q.startswith("TCQ") else "term described" for q in qrels}
    return open_set(folder, dict(qrels), kinds, {q: [{d} for d in g] for q, g in qrels.items()})


def fuse(test: TestSet, names: tuple[str, ...], how: Callable) -> Run:
    """Fuse the first `depth` of each list, so that a reranker has scores for all of them."""
    return {q: how([test.runs[n][q][: test.depth] for n in names]) for q in test.runs[names[0]]}


def rrf(k: float) -> Callable:
    return lambda runs: reciprocal_rank_fusion(runs, k)


def weighted(w: float) -> Callable:
    return lambda runs: weighted_sum(runs, [1 - w, w])


def table(test: TestSet, systems: dict[str, Run], reference: str, wanted, only=None) -> list[dict]:
    """One row per system. The interval is for the difference in the first metric."""
    rows, first = [], wanted[0]
    base = test.per_query(systems[reference], *first)
    print(f"\n### {test.name}: {len(only or base)} queries, compared with {reference}")
    for name, run in systems.items():
        row: dict = {"system": name}
        for metric, k in wanted:
            values = test.per_query(run, metric, k)
            values = {q: v for q, v in values.items() if only is None or q in only}
            row[f"{metric}@{k}"] = round(float(np.mean(list(values.values()))), 4)
            if (metric, k) == first:
                old = {q: base[q] for q in values}
                change = metrics.paired_bootstrap(values, old)
                row["change"] = [round(x, 3) for x in (change.difference, change.low, change.high)]
                for kind in dict.fromkeys(test.kinds.values()):
                    of_kind = [v for q, v in values.items() if test.kinds[q] == kind]
                    if of_kind:
                        row[kind] = round(float(np.mean(of_kind)), 3)
        rows.append(row)
        print(json.dumps(row))
    return rows


def methods(test: TestSet) -> dict[str, Run]:
    qwen, bge = EMBEDDERS
    return {
        **test.runs,
        "bm25+qwen3": fuse(test, ("bm25", qwen), rrf(60)),
        "bm25+bge-m3": fuse(test, ("bm25", bge), rrf(60)),
        "all three": fuse(test, ("bm25", qwen, bge), rrf(60)),
    }


def fusions(test: TestSet, embedder: str) -> dict[str, Run]:
    pair = ("bm25", embedder)
    systems = {f"rrf k={k}": fuse(test, pair, rrf(k)) for k in RRF_K}
    return systems | {f"weight {w}": fuse(test, pair, weighted(w)) for w in WEIGHTS}


def rerankings(test: TestSet, start: Run) -> dict[str, Run]:
    systems: dict[str, Run] = {"no reranker": start}
    for name, scores in test.reranked.items():
        for depth in DEPTHS:
            if depth <= test.depth:
                systems[f"{name} top {depth}"] = {
                    q: rerank(start[q], scores[q], depth) for q in scores
                }
    return systems


def starting_points(test: TestSet, embedder: str, reranker: str) -> dict[str, Run]:
    """What the reranker is given matters too: does it still need both kinds of search?"""
    pair, scores = ("bm25", embedder), test.reranked[reranker]
    starts = {
        "bm25": test.runs["bm25"],
        embedder: test.runs[embedder],
        "rrf k=60": fuse(test, pair, rrf(60)),
        "weight 0.4": fuse(test, pair, weighted(0.4)),
    }
    return {
        f"{name}, reranked": {q: rerank(run[q][: test.depth], scores[q], 50) for q in scores}
        for name, run in starts.items()
    }


def save_ranking(test: TestSet, embedder: str, reranker: str, job: Path, path: Path) -> None:
    """The 50 best passages for each question, unanswerable ones included, for rag-answers."""
    queries = json.loads((job / test.name / "queries.json").read_text(encoding="utf-8"))
    shallow = {n: {q: run[:50] for q, run in test.runs[n].items()} for n in ("bm25", embedder)}
    ranked = {}
    for q, text in queries.items():
        fused = reciprocal_rank_fusion([shallow["bm25"][q], shallow[embedder][q]])[:50]
        ranked[text] = [d for d, _ in rerank(fused, test.reranked[reranker][q], 50)]
    name = f"bm25+{embedder}, {reranker} top 50"
    path.write_text(json.dumps({"name": name, "ranked": ranked}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, nargs="?", default=Path("data/neural"))
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--stella", type=Path, default=Path("data/bench/stella/test.tsv"))
    parser.add_argument("--embedder", choices=EMBEDDERS, default=EMBEDDERS[0])
    parser.add_argument("--reranker", choices=RERANKERS, default=RERANKERS[1])
    parser.add_argument("--save", type=Path, help="save the ranking of the chosen setup")
    parser.add_argument("--out", type=Path, default=Path("data/runs/experiments.json"))
    args = parser.parse_args()

    wanted = [("ndcg", 10), ("found", 8), ("found", 50)]
    results: dict = {}
    sets = []
    if (args.job / "1-questions/out").exists():
        sets.append(open_questions(args.job / "1-questions", args.slice))
    if (args.job / "2-stella/out" / f"{EMBEDDERS[1]}.json").exists():
        sets.append(open_stella(args.job / "2-stella", args.stella))
    for test in sets:
        hybrid = fuse(test, ("bm25", args.embedder), rrf(60))
        only = set(next(iter(test.reranked.values()))) & set(test.qrels) if test.reranked else None
        results[test.name] = {
            "E2 methods": table(test, methods(test), "bm25", wanted),
            "E4 fusion": table(test, fusions(test, args.embedder), "rrf k=60", wanted),
        }
        if test.reranked:
            results[test.name]["E5 rerankers"] = table(
                test, rerankings(test, hybrid), "no reranker", wanted, only
            )
            starts = starting_points(test, args.embedder, args.reranker)
            results[test.name]["E5 starting points"] = table(
                test, starts, "bm25, reranked", wanted, only
            )
    if args.save:
        save_ranking(sets[0], args.embedder, args.reranker, args.job, args.save)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
