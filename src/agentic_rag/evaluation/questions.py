"""The hand-written question set, and a check that every answer is where it says it is.

Evidence is a document, a page and a short quote, not a chunk ID. Chunk IDs change with every
chunking experiment; a quote can be found again in whatever chunks an experiment makes.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

TYPES = ("lookup", "rewording", "multi-document", "revision", "compliance", "unanswerable")
VERDICTS = ("pass", "fail", "insufficient")


@dataclass
class Evidence:
    doc_id: str
    page: int
    quote: str


@dataclass
class Question:
    id: str
    type: str
    question: str
    answer: str
    evidence: list[Evidence]
    verdict: str = ""  # compliance only
    from_table: bool = False
    conflict: bool = False  # the sources disagree, and a good answer says so
    outdated: list[str] = field(default_factory=list)  # superseded documents that mislead
    # What a right answer must contain: every group, in any one of its wordings, lower case.
    facts: list[list[str]] = field(default_factory=list)
    reject: list[str] = field(default_factory=list)  # wordings that only an incomplete answer has
    verdict_phrases: list[str] = field(default_factory=list)  # count as the right verdict
    note: str = ""  # what a reader of the scores should know about this question
    near: str = ""  # unanswerable only: what the corpus does cover


def load(path: Path) -> list[Question]:
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["evidence"] = [Evidence(**e) for e in row["evidence"]]
            questions.append(Question(**row))
    return questions


def squash(text: str) -> str:
    """Ignore spacing, line breaks and hyphens, which differ between parsers and chunkers."""
    return re.sub(r"[\s\-\u00ad\u2010-\u2015]+", "", text).lower()


def problems(questions: Iterable[Question], pages: dict[str, dict[int, str]]) -> list[str]:
    """`pages` holds the text of each page of each document."""
    found, ids = [], set()
    for q in questions:
        if q.id in ids:
            found.append(f"{q.id}: used twice")
        ids.add(q.id)
        if q.type not in TYPES:
            found.append(f"{q.id}: unknown type {q.type}")
        if (q.type == "unanswerable") == bool(q.evidence):
            found.append(f"{q.id}: evidence does not fit the type")
        if (q.type == "unanswerable") == bool(q.facts):
            found.append(f"{q.id}: facts do not fit the type")
        if (q.type == "compliance") != (q.verdict in VERDICTS):
            found.append(f"{q.id}: verdict does not fit the type")
        if q.type == "multi-document" and len({e.doc_id for e in q.evidence}) < 2:
            found.append(f"{q.id}: needs two documents")
        for e in q.evidence:
            if e.doc_id not in pages:
                found.append(f"{q.id}: {e.doc_id} is not in the corpus")
            elif squash(e.quote) not in squash(pages[e.doc_id].get(e.page, "")):
                found.append(f"{q.id}: quote not on page {e.page} of {e.doc_id}: {e.quote}")
    return found


def relevant_chunks(question: Question, chunks: Iterable[dict]) -> dict[str, int]:
    """Chunk ID to grade, for scoring retrieval: every chunk that holds a piece of evidence."""
    grades = {}
    for chunk in chunks:
        text = squash(" ".join([*chunk["path"], chunk["text"]]))
        for e in question.evidence:
            on_page = chunk["first_page"] <= e.page <= chunk["last_page"]
            same_document = chunk["doc_id"] == e.doc_id
            if same_document and on_page and squash(e.quote) in text:
                grades[chunk["chunk_id"]] = 1
    return grades


def main() -> None:
    """Check a question file against an ingested slice: rag-check-questions <file> <slice dir>."""
    import sys

    questions = load(Path(sys.argv[1]))
    pages: dict[str, dict[int, str]] = {}
    with (Path(sys.argv[2]) / "parsed.jsonl").open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            by_page = pages.setdefault(doc["doc_id"], {})
            for block in doc["blocks"]:
                by_page[block["page"]] = f"{by_page.get(block['page'], '')}\n{block['text']}"
    found = problems(questions, pages)
    print("\n".join(found) or f"{len(questions)} questions, every quote found")
    sys.exit(bool(found))
