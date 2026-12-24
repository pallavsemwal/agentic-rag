"""Load BEIR SciFact and STELLA from local copies."""

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Benchmark:
    ids: list[str]
    texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    groups: dict[str, str]  # query -> cluster for the bootstrap


def _qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return qrels


def _jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def load_scifact(folder: Path) -> Benchmark:
    import pyarrow.parquet as pq

    corpus = pq.read_table(folder / "corpus.parquet").to_pylist()
    queries = pq.read_table(folder / "queries.parquet").to_pylist()
    qrels = _qrels(folder / "test.tsv")
    return Benchmark(
        ids=[str(r["_id"]) for r in corpus],
        texts=[f"{r['title']} {r['text']}" for r in corpus],
        queries={str(q["_id"]): q["text"] for q in queries if str(q["_id"]) in qrels},
        qrels=qrels,
        groups={q: q for q in qrels},
    )


def load_stella(folder: Path, every: int = 1) -> Benchmark:
    """`every=8` keeps each eighth passage plus every correct one: about 300,000 passages."""
    qrels = _qrels(folder / "test.tsv")
    needed = {d for grades in qrels.values() for d in grades}
    ids, texts = [], []
    for number, row in enumerate(_jsonl(folder / "corpus.jsonl")):
        if number % every == 0 or row["_id"] in needed:
            ids.append(row["_id"])
            texts.append(row["text"])
    queries = {q["_id"]: q["text"] for q in _jsonl(folder / "queries_en.jsonl")}
    return Benchmark(ids, texts, queries, qrels, {q: next(iter(g)) for q, g in qrels.items()})
