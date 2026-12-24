import math
import random

import bm25s
import numpy as np
import pytest
import pytrec_eval

from agentic_rag.evaluation import metrics
from agentic_rag.search.bm25 import BM25
from agentic_rag.search.text import tokenize


def random_case(seed):
    rng = random.Random(seed)
    qrels, run = {}, {}
    for q in range(30):
        docs = [f"d{i}" for i in range(40)]
        qrels[f"q{q}"] = {d: rng.choice([0, 1, 1, 2]) for d in rng.sample(docs, 6)}
        qrels[f"q{q}"]["d0"] = 1
        run[f"q{q}"] = rng.sample(docs, 25)
    return qrels, run


@pytest.mark.parametrize("seed", range(5))
def test_metrics_match_trec_eval(seed):
    qrels, run = random_case(seed)
    names = {"ndcg_cut.10", "recall.10", "P.10", "recip_rank"}
    scored = {q: {d: float(-i) for i, d in enumerate(docs)} for q, docs in run.items()}
    theirs = pytrec_eval.RelevanceEvaluator(qrels, names).evaluate(scored)
    pairs = [("ndcg", 10, "ndcg_cut_10"), ("recall", 10, "recall_10"), ("precision", 10, "P_10")]
    for name, k, key in [*pairs, ("mrr", 1000, "recip_rank")]:
        ours = metrics.per_query(run, qrels, name, k)
        for q in qrels:
            assert ours[q] == pytest.approx(theirs[q][key], abs=1e-6)


def test_unanswered_query_scores_zero():
    assert metrics.evaluate({}, {"q": {"d": 1}}, [("ndcg", 10)]) == {"ndcg@10": 0}


def test_bootstrap_matches_normal_theory_and_calls_ties():
    rng = np.random.default_rng(1)
    old = {str(i): 0.0 for i in range(400)}
    new = {str(i): float(v) for i, v in enumerate(rng.normal(0.2, 1, 400))}
    result = metrics.paired_bootstrap(new, old)
    spread = 1.96 * np.std(list(new.values())) / math.sqrt(400)
    assert result.high - result.difference == pytest.approx(spread, rel=0.1)
    assert result.verdict == "better"
    assert metrics.paired_bootstrap(old, old).verdict == "tie"


def test_bootstrap_widens_for_clustered_queries():
    rng = np.random.default_rng(2)
    values = rng.normal(0, 1, 100)
    new = {f"{i}-{j}": float(values[i]) for i in range(100) for j in range(4)}
    old = dict.fromkeys(new, 0.0)
    alone = metrics.paired_bootstrap(new, old)
    grouped = metrics.paired_bootstrap(new, old, groups={q: q.split("-")[0] for q in new})
    assert (grouped.high - grouped.low) > 1.7 * (alone.high - alone.low)


def test_bootstrap_refuses_different_queries():
    with pytest.raises(ValueError, match="same queries"):
        metrics.paired_bootstrap({"a": 1.0}, {"b": 1.0})


def test_bm25_matches_library():
    rng = random.Random(3)
    words = [f"w{i}" for i in range(50)]
    docs = [" ".join(rng.choices(words, k=rng.randint(3, 40))) for _ in range(200)]
    ours = BM25(k1=1.2, b=0.75, tokenizer=str.split).fit([str(i) for i in range(200)], docs)
    library = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    library.index([d.split() for d in docs], show_progress=False)
    for query in (["w1", "w2"], ["w7", "w30", "w49"]):
        assert ours.scores(" ".join(query)) == pytest.approx(library.get_scores(query), abs=1e-4)


def test_filter_is_applied_before_ranking():
    index = BM25().fit(["a", "b", "c"], ["valve leak leak", "valve leak", "pump"])
    assert [d for d, _ in index.search("valve leak", k=1)] == ["a"]
    allowed = np.array([False, True, True])
    assert [d for d, _ in index.search("valve leak", k=3, allowed=allowed)] == ["b"]


def test_document_numbers_are_searchable_whole_and_in_parts():
    assert tokenize("NASA-STD-5001B") == ["nasa", "std", "5001b", "nasa-std-5001b"]
    assert tokenize("the state-of-the-art valves") == ["state", "art", "valv"]
