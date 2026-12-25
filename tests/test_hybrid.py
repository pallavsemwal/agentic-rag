import json

import numpy as np
import pytest

from agentic_rag.rag.hybrid import HybridSearch, SavedSearch
from agentic_rag.rag.passages import Passage


def passage(name, text):
    return Passage(name, "d", "Doc", [], text, 1, 1, "")


PASSAGES = [passage("a", "glass strength"), passage("b", "paint"), passage("c", "window panes")]
VECTORS = np.array([[0.6, 0.8], [0.0, 1.0], [1.0, 0.0]])


class East:
    name = "east"

    def queries(self, texts):
        return np.array([[1.0, 0.0]] * len(texts))


class Prefers:
    name = "prefers"

    def __init__(self, word):
        self.word = word

    def score(self, pairs):
        return np.array([float(self.word in text) for _, text in pairs])


def test_a_passage_without_the_query_words_is_found_by_meaning_and_lifted():
    search = HybridSearch(PASSAGES, VECTORS, East(), Prefers("panes"), depth=2)
    assert [p.chunk_id for p in search.keyword.search("glass", 3)] == ["a"]
    assert [p.chunk_id for p in search.search("glass", 3)] == ["c", "a"]


def test_vectors_must_match_the_passages():
    with pytest.raises(ValueError, match="2 vectors for 3 passages"):
        HybridSearch(PASSAGES, VECTORS[:2], East(), Prefers("x"))


def test_saved_rankings_are_replayed(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"name": "x", "ranked": {"q?": ["b", "a"]}}))
    assert [p.chunk_id for p in SavedSearch(PASSAGES, path).search("q?", 1)] == ["b"]
