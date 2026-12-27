"""Keyword search and search by meaning together, then a reranker over the best of both.

`HybridSearch` runs the models. `SavedSearch` replays rankings computed elsewhere, so that answers
can be scored on a machine without a GPU.
"""

import json
from pathlib import Path

import numpy as np

from ..search.fusion import reciprocal_rank_fusion, rerank
from .passages import KeywordSearch, Passage


class HybridSearch:
    """BM25 and embedding search give `depth` passages each; RRF merges them; the reranker reads
    the first `depth` of the merged list."""

    def __init__(self, passages: list[Passage], vectors: np.ndarray, embedder, reranker, depth=50):
        if len(vectors) != len(passages):
            raise ValueError(f"{len(vectors)} vectors for {len(passages)} passages")
        self.keyword = KeywordSearch(passages)
        self.ids = list(self.keyword.passages)
        self.vectors = vectors.astype(np.float32)
        self.embedder, self.reranker, self.depth = embedder, reranker, depth
        self.name = f"bm25+{embedder.name}, {reranker.name} top {depth}"

    def by_meaning(self, query: str, allowed: np.ndarray | None = None) -> list[tuple[str, float]]:
        cosine = self.vectors @ self.embedder.queries([query])[0].astype(np.float32)
        if allowed is not None:
            cosine = np.where(allowed, cosine, -np.inf)
        k = min(self.depth, int(np.isfinite(cosine).sum()))
        if not k:
            return []
        top = np.argpartition(-cosine, k - 1)[:k]
        top = top[np.argsort(-cosine[top], kind="stable")]
        return [(self.ids[i], float(cosine[i])) for i in top]

    def search(self, query: str, k: int, without: frozenset[str] = frozenset()) -> list[Passage]:
        """`without` holds doc_ids to leave out before ranking, so they take no place."""
        allowed = self.keyword.allowed(without)
        keyword = self.keyword.index.search(query, self.depth, allowed)
        fused = reciprocal_rank_fusion([keyword, self.by_meaning(query, allowed)])[: self.depth]
        if not fused:
            return []
        texts = [self.keyword.passages[i].searchable for i, _ in fused]
        scores = self.reranker.score([(query, text) for text in texts])
        by_id = {i: float(s) for (i, _), s in zip(fused, scores, strict=True)}
        best = rerank(fused, by_id, self.depth)
        return [self.keyword.passages[i] for i, _ in best[:k]]


class SavedSearch:
    """Rankings saved by `rag-experiments --save`, looked up by the exact question text."""

    def __init__(self, passages: list[Passage], path: Path):
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.passages = {p.chunk_id: p for p in passages}
        self.name, self.ranked = saved["name"], saved["ranked"]

    def search(self, query: str, k: int) -> list[Passage]:
        return [self.passages[i] for i in self.ranked[query][:k]]


def load_vectors(folder: Path) -> np.ndarray:
    parts = sorted(folder.glob("part-*.npy"))
    if not parts:
        raise FileNotFoundError(f"no vectors in {folder}")
    return np.concatenate([np.load(p) for p in parts])


def from_folder(passages: list[Passage], vectors: Path, reranker: str) -> HybridSearch:
    """`vectors` is a folder written by neural.py, named after its embedding model."""
    from ..search.neural import Embedder, Reranker

    return HybridSearch(passages, load_vectors(vectors), Embedder(vectors.name), Reranker(reranker))
