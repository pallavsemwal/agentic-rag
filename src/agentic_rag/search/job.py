"""Write the inputs for `neural.py`: rag-neural-job <folder>.

Two test sets: the 60 questions over the slice, and a part of the STELLA benchmark. Files stay
below 24 MB each, so that they can be sent to another machine.
"""

import argparse
import json
import lzma
import random
import shutil
from pathlib import Path

from ..evaluation import benchmarks
from ..evaluation.questions import load as load_questions
from ..rag.passages import load
from .bm25 import BM25

PER_FILE = 40_000


def write_set(
    folder: Path, ids: list[str], texts: list[str], queries: dict[str, str], settings: dict
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(ids), PER_FILE):
        path = folder / f"passages-{start // PER_FILE:03}.jsonl.xz"
        with lzma.open(path, "wt", encoding="utf-8", preset=3) as f:
            for i in range(start, min(start + PER_FILE, len(ids))):
                f.write(json.dumps({"id": ids[i], "text": texts[i]}, ensure_ascii=False) + "\n")
    index = BM25().fit(ids, texts)
    found = {q: index.search(text, settings["keep"]) for q, text in queries.items()}
    for name, content in (("bm25", found), ("queries", queries), ("settings", settings)):
        path = folder / f"{name}.json"
        path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--stella", type=Path, default=Path("data/bench/stella"))
    parser.add_argument("--every", type=int, default=8, help="keep each n-th STELLA passage")
    args = parser.parse_args()

    questions = {q.id: q.question for q in load_questions(Path("eval/questions-60.jsonl"))}
    passages = load(args.slice)
    write_set(
        args.folder / "1-questions",
        [p.chunk_id for p in passages],
        [p.searchable for p in passages],
        questions,
        {"keep": 200, "depth": 100, "rerank": list(questions)},
    )
    bench = benchmarks.load_stella(args.stella, args.every)
    sample = sorted(random.Random(0).sample(sorted(bench.queries), 300))
    settings = {"keep": 200, "depth": 50, "rerank": sample}
    write_set(args.folder / "2-stella", bench.ids, bench.texts, bench.queries, settings)
    shutil.copy(Path(__file__).with_name("neural.py"), args.folder)


if __name__ == "__main__":
    main()
