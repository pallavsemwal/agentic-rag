"""Write the inputs for `neural.py`: rag-neural-job <folder>.

With --embed-new-in <slice>, the folder gets only the passages that are not in --slice, or whose
text differs, and `neural.py` computes only their vectors. `rag-neural-job <folder> --embed-new-in
<slice> --join <old vectors> --vectors <new folder>` puts old and new vectors in one folder.

Two test sets: the 60 questions over the slice, and a part of the STELLA benchmark. Files stay
below 24 MB each, so that they can be sent to another machine.
"""

import argparse
import json
import lzma
import random
import shutil
from pathlib import Path

import numpy as np

from ..evaluation import benchmarks
from ..evaluation.questions import load as load_questions
from ..rag.hybrid import load_vectors
from ..rag.passages import Passage, load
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


def new_passages(old: list[Passage], new: list[Passage]) -> tuple[list[int], np.ndarray]:
    """Positions in `new` without a vector, and for the others the position in `old`."""
    where = {(p.chunk_id, p.searchable): i for i, p in enumerate(old)}
    source = np.array([where.get((p.chunk_id, p.searchable), -1) for p in new])
    return np.flatnonzero(source < 0).tolist(), source


def write_new(folder: Path, old: list[Passage], new: list[Passage], embedder: str) -> int:
    folder = folder / "vectors"
    folder.mkdir(parents=True, exist_ok=True)
    todo, _ = new_passages(old, new)
    for start in range(0, len(todo), PER_FILE):
        path = folder / f"passages-{start // PER_FILE:03}.jsonl.xz"
        with lzma.open(path, "wt", encoding="utf-8", preset=3) as f:
            for i in todo[start : start + PER_FILE]:
                f.write(json.dumps({"text": new[i].searchable}, ensure_ascii=False) + "\n")
    (folder / "settings.json").write_text(json.dumps({"embed": embedder}))
    shutil.copy(Path(__file__).with_name("neural.py"), folder.parent)
    return len(todo)


def join(
    old: list[Passage], new: list[Passage], known: np.ndarray, added: np.ndarray, out: Path
) -> None:
    todo, source = new_passages(old, new)
    if len(added) != len(todo) or len(known) != len(old):
        raise ValueError(f"{len(added)} new vectors for {len(todo)} passages")
    vectors = known[source]
    vectors[todo] = added
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "part-00000000.npy", vectors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--stella", type=Path, default=Path("data/bench/stella"))
    parser.add_argument("--every", type=int, default=8, help="keep each n-th STELLA passage")
    parser.add_argument("--embed-new-in", type=Path, help="a larger slice")
    parser.add_argument("--embedder", default="bge-m3")
    parser.add_argument("--join", type=Path, help="folder with the vectors of --slice")
    parser.add_argument("--vectors", type=Path, help="where --join writes")
    args = parser.parse_args()

    if args.embed_new_in:
        old, new = load(args.slice), load(args.embed_new_in)
        if args.join:
            added = load_vectors(args.folder / "vectors" / "out" / args.embedder)
            join(old, new, load_vectors(args.join), added, args.vectors)
        else:
            print(write_new(args.folder, old, new, args.embedder), "passages to embed")
        return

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
