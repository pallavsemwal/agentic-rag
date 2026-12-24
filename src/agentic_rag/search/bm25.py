"""BM25 over a sparse matrix.

score(q, d) = sum over query terms t of  idf(t) * tf / (tf + k1 * (1 - b + b * |d| / avg|d|))

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

Everything except the query is known at indexing time, so each (term, document) weight is
computed once and a query is a sum of a few sparse rows.
"""

from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from .text import tokenize


class BM25:
    def __init__(
        self,
        k1: float = 0.9,
        b: float = 0.4,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ):
        self.k1, self.b, self.tokenizer = k1, b, tokenizer

    def fit(self, ids: Sequence[str], texts: Iterable[str]) -> "BM25":
        self.ids = list(ids)
        self.vocab: dict[str, int] = {}
        terms, docs, counts, lengths = array("i"), array("i"), array("i"), array("i")
        for number, text in enumerate(texts):
            tokens = self.tokenizer(text)
            lengths.append(len(tokens))
            for term, count in Counter(tokens).items():
                terms.append(self.vocab.setdefault(term, len(self.vocab)))
                docs.append(number)
                counts.append(count)
        if len(lengths) != len(self.ids):
            raise ValueError("ids and texts differ in length")
        term = np.frombuffer(terms, dtype=np.int32)
        order = np.argsort(term, kind="stable")
        doc = np.frombuffer(docs, dtype=np.int32)[order]
        tf = np.frombuffer(counts, dtype=np.int32)[order].astype(np.float32)
        length = np.frombuffer(lengths, dtype=np.int32).astype(np.float32)

        df = np.bincount(term, minlength=len(self.vocab))
        self.starts = np.concatenate([[0], np.cumsum(df)])
        idf = np.log(1 + (len(self.ids) - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = self.k1 * (1 - self.b + self.b * length / max(float(length.mean()), 1e-9))
        self.postings = doc
        self.weights = np.repeat(idf, df) * tf / (tf + norm[doc])
        return self

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(len(self.ids), dtype=np.float32)
        for term, count in Counter(self.tokenizer(query)).items():
            row = self.vocab.get(term)
            if row is not None:
                span = slice(self.starts[row], self.starts[row + 1])
                total[self.postings[span]] += count * self.weights[span]
        return total

    def search(
        self, query: str, k: int = 10, allowed: np.ndarray | None = None
    ) -> list[tuple[str, float]]:
        """Best k documents. `allowed` is a boolean mask applied before ranking."""
        scores = self.scores(query)
        if allowed is not None:
            scores = np.where(allowed, scores, 0)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.array([], dtype=int)
        top = top[np.lexsort((top, -scores[top]))]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]
