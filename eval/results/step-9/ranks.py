# Rank of the best source passage in each stage before the reranker, with 1000 candidates kept
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from agentic_rag.evaluation.answers import relevant_chunks
from agentic_rag.evaluation.questions import Question
from agentic_rag.evaluation.questions import load as lq
from agentic_rag.rag.hybrid import load_vectors
from agentic_rag.rag.passages import KeywordSearch, load
from agentic_rag.search.fusion import reciprocal_rank_fusion
from agentic_rag.search.neural import Embedder

torch.set_num_threads(1)
name, sl, vec = sys.argv[1:4]
P = load(Path(sl))
K = KeywordSearch(P)
ids = list(K.passages)
V = load_vectors(Path(vec))
E = Embedder("bge-m3")
by = {}
for p in P:
    by.setdefault(p.doc_id, []).append(p)
if V.dtype != np.float32:
    V = V.astype(np.float32)
t = time.time()
n = 0
with open(f"eval/results/step-9/ranks-{name}.jsonl", "w") as f:
    for st in ("60c", "60", "30b"):
        for q in lq(Path(f"eval/questions-{st}.jsonl")):
            if not q.evidence:
                continue
            t0 = time.perf_counter()
            b = [i for i, _ in K.index.search(q.question, 1000)]
            tb = time.perf_counter() - t0
            c = V @ E.queries([q.question])[0].astype(np.float32)
            top = np.argpartition(-c, 1000)[:1000]
            top = top[np.argsort(-c[top])]
            d = [ids[i] for i in top]
            row = {"set": st, "id": q.id, "type": q.type, "bm25_s": tb, "ev": []}
            for e in q.evidence:
                docs = {e.doc_id} if hasattr(e, "doc_id") else {e["doc_id"]}
                rel = relevant_chunks(
                    Question(q.id, q.type, "", "", [e]),
                    [asdict(p) for x in docs for p in by.get(x, [])],
                )
                rel = (
                    set(rel)
                    if not rel or isinstance(next(iter(rel)), str)
                    else {r["chunk_id"] for r in rel}
                )
                r = lambda L, rel=rel: next((i + 1 for i, x in enumerate(L) if x in rel), None)
                o = {"n": len(rel), "bm25": r(b), "dense": r(d)}
                for m in (50, 100, 200):
                    F = [
                        i
                        for i, _ in reciprocal_rank_fusion(
                            [[(i, 0) for i in b[:m]], [(i, 0) for i in d[:m]]]
                        )
                    ]
                    o[f"rrf{m}"] = r(F[:m])
                row["ev"].append(o)
            f.write(json.dumps(row) + "\n")
print("done", name)
