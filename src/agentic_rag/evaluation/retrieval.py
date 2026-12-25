"""Score search alone on the question set: rag-search <slice dir>.

"Evidence found @k" is the share of a question's evidence that is in the first k passages. The
rank measures count a passage as relevant if it holds a piece of evidence.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ..rag.passages import KeywordSearch, load
from . import metrics
from .answers import evidence_share, mean
from .cli import log
from .questions import TYPES, relevant_chunks
from .questions import load as load_questions

DEPTHS = (5, 8, 10, 20, 50)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slice", type=Path, nargs="?", default=Path("data/ingest/slice-1000"))
    parser.add_argument("--questions", type=Path, default=Path("eval/questions-60.jsonl"))
    args = parser.parse_args()
    questions = [q for q in load_questions(args.questions) if q.evidence]
    passages = load(args.slice)
    search = KeywordSearch(passages)
    chunks = defaultdict(list)
    for p in passages:
        chunks[p.doc_id].append(asdict(p))

    run, qrels, found = {}, {}, {}
    for q in questions:
        hits = search.search(q.question, max(DEPTHS))
        run[q.id] = [p.chunk_id for p in hits]
        near = (c for doc in {e.doc_id for e in q.evidence} for c in chunks[doc])
        qrels[q.id] = relevant_chunks(q, near)
        found[q.id] = {k: evidence_share(q, hits[:k]) for k in DEPTHS}

    table = {}
    for kind in ("all", *TYPES):
        ids = [q.id for q in questions if kind in ("all", q.type)]
        if ids:
            ranks = metrics.evaluate(run, {i: qrels[i] for i in ids}, [("ndcg", 10), ("mrr", 10)])
            table[kind] = {f"found@{k}": mean(found[i][k] for i in ids) for k in DEPTHS}
            table[kind] |= {name: round(v, 4) for name, v in ranks.items()}
            print(f"{kind:15} {len(ids):3} {json.dumps(table[kind])}")
    flat = {f"{kind}_{name}": v for kind, row in table.items() for name, v in row.items()}
    log("questions-60-search", {"search": search.name, "passages": len(passages)}, flat)


if __name__ == "__main__":
    main()
