"""Near-duplicate documents, found with MinHash so that 20,000 documents need no pairwise pass.

Word overlap alone is not enough here. Two reports from one test series can share almost all
their text and differ only in the part number and results, and two revisions of a standard can
differ by one limit. So a pair must also agree on its numbers, and revisions never merge.
"""

import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from itertools import combinations

import numpy as np

WORD = re.compile(r"[a-z]+")
FIGURES = re.compile(r"[a-z]*\d[\w.\-]*")
PERMUTATIONS, BANDS = 128, 16
PRIME = (1 << 31) - 1
_rng = np.random.default_rng(11)
_A = _rng.integers(1, PRIME, PERMUTATIONS, dtype=np.int64)
_B = _rng.integers(0, PRIME, PERMUTATIONS, dtype=np.int64)


def shingles(text: str, size: int = 5) -> set[int]:
    words = WORD.findall(text.lower())
    return {
        zlib.crc32(" ".join(words[i : i + size]).encode()) % PRIME
        for i in range(max(1, len(words) - size + 1))
    }


def signature(items: set[int]) -> np.ndarray:
    values = np.fromiter(items, dtype=np.int64, count=len(items))
    lowest = np.full(PERMUTATIONS, PRIME, dtype=np.int64)
    for start in range(0, len(values), 4096):
        hashed = (values[start : start + 4096, None] * _A + _B) % PRIME
        lowest = np.minimum(lowest, hashed.min(axis=0))
    return lowest


def _agreement(a: Counter, b: Counter) -> float:
    union = (a | b).total()
    return (a & b).total() / union if union else 1.0


def _numbers(text: str) -> Counter:
    return Counter(FIGURES.findall(text.lower()))


def find_duplicates(
    texts: dict[str, str],
    may_merge: Callable[[str, str], bool] = lambda a, b: True,
    words_threshold: float = 0.9,
    numbers_threshold: float = 0.9,
    minimum_words: int = 100,
) -> list[list[str]]:
    """Groups of the same document, each in the order of `texts`."""
    keys = [k for k, text in texts.items() if len(WORD.findall(text.lower())) >= minimum_words]
    sets = {k: shingles(texts[k]) for k in keys}
    buckets: dict[tuple, list[str]] = defaultdict(list)
    rows = PERMUTATIONS // BANDS
    for key in keys:
        sig = signature(sets[key])
        for band in range(BANDS):
            buckets[(band, sig[band * rows : (band + 1) * rows].tobytes())].append(key)
    candidates = {pair for keys_ in buckets.values() for pair in combinations(keys_, 2)}

    parent = {k: k for k in keys}

    def root(key: str) -> str:
        while parent[key] != key:
            key = parent[key]
        return key

    order = {k: i for i, k in enumerate(keys)}
    for a, b in sorted(candidates, key=lambda p: (order[p[0]], order[p[1]])):
        overlap = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
        if overlap < words_threshold or not may_merge(a, b):
            continue
        if _agreement(_numbers(texts[a]), _numbers(texts[b])) < numbers_threshold:
            continue
        first, second = sorted((root(a), root(b)), key=order.__getitem__)
        parent[second] = first
    groups: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        groups[root(key)].append(key)
    return [g for g in groups.values() if len(g) > 1]
