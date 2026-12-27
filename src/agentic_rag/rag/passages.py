"""The searchable passages of an ingested slice."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..search.bm25 import BM25


@dataclass
class Passage:
    chunk_id: str
    doc_id: str
    document: str
    path: list[str]
    text: str
    first_page: int
    last_page: int
    url: str

    @property
    def heading(self) -> str:
        pages = f"page {self.first_page}"
        if self.last_page != self.first_page:
            pages = f"pages {self.first_page}-{self.last_page}"
        return " > ".join([self.document, *self.path]) + f" ({pages})"

    @property
    def searchable(self) -> str:
        return " > ".join([self.document, *self.path]) + "\n" + self.text


def rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def document_name(document: dict) -> str:
    standard = document.get("standard")
    if not standard:
        return document["title"]
    number = " ".join(filter(None, [standard["number"], standard["revision"]]))
    return f"{number}: {document['title']}"


def load(slice_dir: Path) -> list[Passage]:
    documents = {d["doc_id"]: d for d in rows(slice_dir / "documents.jsonl")}
    names = {doc_id: document_name(d) for doc_id, d in documents.items()}
    return [
        Passage(
            c["chunk_id"],
            c["doc_id"],
            names[c["doc_id"]],
            c["path"],
            c["text"],
            c["first_page"],
            c["last_page"],
            documents[c["doc_id"]]["url"],
        )
        for c in rows(slice_dir / "chunks.jsonl")
    ]


class KeywordSearch:
    name = "bm25"

    def __init__(self, passages: list[Passage]):
        self.passages = {p.chunk_id: p for p in passages}
        self.index = BM25().fit(list(self.passages), (p.searchable for p in passages))

    def allowed(self, without: frozenset[str]) -> np.ndarray | None:
        """Which passages remain when these documents are left out. None means all."""
        if not without:
            return None
        return np.array([p.doc_id not in without for p in self.passages.values()])

    def search(self, query: str, k: int, without: frozenset[str] = frozenset()) -> list[Passage]:
        found = self.index.search(query, k, self.allowed(without))
        return [self.passages[chunk_id] for chunk_id, _ in found]
