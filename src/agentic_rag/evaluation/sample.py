"""Draw answers for hand labelling: rag-sample <run.jsonl> ... --out labels.json

Half of them are wrong by the rules and half are right, because labels are most useful where the
two kinds are balanced. The labeller sees neither the score nor the model. Weight results by
`wrong` before quoting a rate for all answers.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from ..rag.passages import load


def draw(rows: list[dict], count: int, seed: int = 0) -> list[dict]:
    """`count` answers, half wrong where there are enough, each question as rarely as possible."""
    rng = random.Random(seed)
    unique = {(r["id"], r["answer"]): r for r in rows if r.get("answered")}
    used: Counter[str] = Counter()
    chosen = []
    for wanted, target in ((False, count // 2), (True, count)):
        pool = [r for r in unique.values() if r["correct"] is wanted]
        rng.shuffle(pool)
        while pool and len(chosen) < target:
            row = min(pool, key=lambda r: used[r["id"]])
            pool.remove(row)
            used[row["id"]] += 1
            chosen.append(row)
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--out", type=Path, required=True, help="what the labeller sees")
    parser.add_argument("--key", type=Path, required=True, help="which answer each label is for")
    args = parser.parse_args()
    passages = {p.chunk_id: p for p in load(args.slice)}
    rows = [
        json.loads(line) | {"run": run.stem}
        for run in args.runs
        for line in run.read_text(encoding="utf-8").splitlines()
    ]
    shown, key = [], []
    for r in draw(rows, args.count):
        label = hashlib.sha256(f"{r['id']}\n{r['answer']}".encode()).hexdigest()[:10]
        sources = [passages[i] for i in r["cited"]]
        shown.append(
            {
                "id": label,
                "question": r["question"],
                "answer": r["answer"],
                "passages": [{"heading": p.heading, "text": p.text, "url": p.url} for p in sources],
            }
        )
        key.append({"label": label, "id": r["id"], "run": r["run"], "correct": r["correct"]})
    lines = ",\n".join(json.dumps(r, ensure_ascii=False) for r in shown)
    args.out.write_text(f"[\n{lines}\n]\n", encoding="utf-8")
    args.key.write_text("".join(json.dumps(k) + "\n" for k in key), encoding="utf-8")


if __name__ == "__main__":
    main()
