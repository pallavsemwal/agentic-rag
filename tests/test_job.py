import json
import lzma

import numpy as np

from agentic_rag.rag.passages import Passage
from agentic_rag.search.job import join, new_passages, write_new


def passage(name, text):
    return Passage(name, "d", "Report", [], text, 1, 1, "")


def test_only_new_and_changed_passages_get_new_vectors(tmp_path):
    old = [passage("a", "one"), passage("b", "two")]
    new = [passage("a", "one"), passage("b", "changed"), passage("c", "three")]
    assert new_passages(old, new)[0] == [1, 2]
    assert write_new(tmp_path, old, new, "bge-m3") == 2
    with lzma.open(tmp_path / "vectors" / "passages-000.jsonl.xz", "rt") as f:
        assert [json.loads(line)["text"] for line in f] == ["Report\nchanged", "Report\nthree"]
    known, added = np.array([[1.0], [2.0]]), np.array([[20.0], [30.0]])
    join(old, new, known, added, tmp_path / "out")
    assert np.load(tmp_path / "out" / "part-00000000.npy").tolist() == [[1.0], [20.0], [30.0]]
