"""Everything about single documents: find one, summarise it, and follow its references."""

import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .llm import LLM
from .rag.document_summary import DocumentSummariser, DocumentSummary, Kept
from .rag.passages import Passage, document_name, rows
from .references.links import Links

SUMMARIES = "document-summaries.jsonl"


@dataclass
class Found:
    doc_id: str
    name: str
    date: str
    pages: int
    status: str  # of a standard: current or superseded
    url: str


class Library:
    def __init__(self, slice_dir: Path, passages: list[Passage]):
        self.slice_dir = slice_dir
        self.documents = {d["doc_id"]: d for d in rows(slice_dir / "documents.jsonl")}
        self.by_document: dict[str, list[Passage]] = defaultdict(list)
        for p in passages:
            self.by_document[p.doc_id].append(p)
        self.kept = Kept(slice_dir / SUMMARIES)
        self.locks: dict[tuple, threading.Lock] = defaultdict(threading.Lock)
        try:
            self.links = Links.load(slice_dir)
        except FileNotFoundError:  # rag-references has not been run
            self.links = None

    def found(self, doc_id: str) -> Found:
        d = self.documents[doc_id]
        standard = d.get("standard")
        status = ("current" if standard["current"] else "superseded") if standard else ""
        pages, url = d.get("pages", 0), d.get("url", "")
        return Found(doc_id, document_name(d), d.get("date", ""), pages, status, url)

    def find(self, text: str, limit: int = 20) -> list[Found]:
        """Documents whose number or title has every word, current editions first."""
        words = re.findall(r"[a-z0-9.]+", text.lower())
        hits = [
            self.found(doc_id)
            for doc_id, d in self.documents.items()
            if self.by_document.get(doc_id)
            and all(w in f"{doc_id} {document_name(d)}".lower() for w in words)
        ]
        return sorted(hits, key=lambda f: (f.status == "superseded", f.name))[:limit]

    def original(self, doc_id: str) -> str:
        """A copy has no passages of its own, so the document it repeats stands in for it.
        Raises KeyError if there is no such document."""
        return self.documents[doc_id].get("duplicate_of") or doc_id

    def summary(
        self, doc_id: str, llm: LLM, reviewer: LLM | None = None
    ) -> tuple[DocumentSummary, bool]:
        """The summary, and whether it was already there. Raises KeyError for an unknown document,
        ValueError for one without readable text and LLMError if the model fails."""
        doc_id = self.original(doc_id)
        passages = self.by_document.get(doc_id)
        if not passages:
            raise ValueError("This document has no readable text")
        key = (doc_id, llm.name, reviewer.name if reviewer else "")
        with self.locks[key]:  # two people asking at once pay for one summary
            if kept := self.kept.get(*key):
                return kept, True
            summary = DocumentSummariser(llm, reviewer).summarise(passages)
            # Without the review that was asked for, the next request should try again.
            if summary.points and (summary.reviewed or not reviewer):
                self.kept.put(summary, *key)
            return summary, False
