"""Tokenizer for keyword search."""

import re
from functools import lru_cache

import Stemmer

# Letters and digits stay together, and inner hyphens, dots and slashes add the joined form,
# so "NASA-STD-5001B" is findable whole as well as by its parts.
TOKEN = re.compile(r"[^\W_]+(?:[-./][^\W_]+)*", re.UNICODE)
PART = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "if",
        "in",
        "into",
        "is",
        "it",
        "no",
        "not",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "will",
        "with",
    ]
)
_stemmer = Stemmer.Stemmer("english")


@lru_cache(maxsize=500_000)
def _terms(token: str) -> tuple[str, ...]:
    parts = PART.findall(token)
    terms = [_stemmer.stemWord(p) for p in parts if p not in STOPWORDS]
    if len(parts) > 1 and any(c.isdigit() for c in token):
        terms.append(token)
    return tuple(terms)


def tokenize(text: str) -> list[str]:
    return [term for token in TOKEN.findall(text.lower()) for term in _terms(token)]
