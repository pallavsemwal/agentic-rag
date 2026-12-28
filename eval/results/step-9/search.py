# Same questions, same search, three sizes of index: where is the evidence, and how long does it take?
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from agentic_rag.evaluation.answers import evidence_share
from agentic_rag.evaluation.questions import load as lq
from agentic_rag.rag.hybrid import from_folder
from agentic_rag.rag.passages import load
from agentic_rag.rag.revisions import Register, RevisionSearch

torch.set_num_threads(4)
name, sl, vec, sets = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
t = time.time()
P = load(Path(sl))
s = from_folder(P, Path(vec), "bge-reranker-v2-m3")
s.depth = int(os.environ.get("DEPTH", "50"))
reg = Register.load(Path(sl))
print(name, "loaded", len(P), round(time.time() - t), "s", flush=True)
# spot check: vectors belong to their passages
ix = np.random.default_rng(3).choice(len(P), 12, replace=False)
print(
    "cosine",
    (s.embedder.passages([P[i].searchable for i in ix]) * s.vectors[ix]).sum(1).round(4).tolist(),
    flush=True,
)
T = {}


def timed(o, m, k):
    f = getattr(o, m)

    def g(*a, **kw):
        t = time.perf_counter()
        r = f(*a, **kw)
        T[k] = T.get(k, 0) + time.perf_counter() - t
        return r

    setattr(o, m, g)


timed(s.keyword.index, "search", "bm25")
timed(s, "by_meaning", "dense")
timed(s.embedder, "queries", "embed")
timed(s.reranker, "score", "rerank")
rs = RevisionSearch(s, reg).with_titles(P)
with open(f"eval/results/step-9/search-{name}.jsonl", "w") as f:
    for st in sets:
        for q in lq(Path(st)):
            T.clear()
            t = time.perf_counter()
            got = rs.search(q.question, 8)
            dt = time.perf_counter() - t
            row = {
                "set": Path(st).stem,
                "id": q.id,
                "type": q.type,
                "share": evidence_share(q, got) if q.evidence else None,
                "top": [p.chunk_id for p in got],
                "s": round(dt, 2),
                **{k: round(v, 3) for k, v in T.items()},
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(name, q.id, row["share"], row["s"], flush=True)
print("peak GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "done", name, flush=True)
