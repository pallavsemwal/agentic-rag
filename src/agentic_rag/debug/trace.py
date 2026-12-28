"""Run a question through the real pipeline and keep everything that happened on the way.

Search, prompt, model call and scoring are the ones the API and the evaluation use. This module
only watches them, so what the page shows is what those would do.
"""

import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..evaluation.answers import score
from ..evaluation.questions import Question, relevant_chunks
from ..evaluation.questions import load as load_questions
from ..library import Library
from ..llm import LLM, LLMError, connect
from ..rag.answer import Answerer
from ..rag.passages import KeywordSearch, Passage, document_name, load, rows
from ..search.text import TOKEN, tokenize


class Recorder:
    """Wraps a model and keeps the exact prompt and the outcome of every attempt."""

    def __init__(self, llm: LLM):
        self.llm, self.name = llm, llm.name
        self.system = self.user = ""
        self.attempts: list[dict] = []

    def generate(self, system, user, schema):
        self.system, self.user = system, user
        started = time.perf_counter()
        attempt = {"error": "", "raw": ""}
        self.attempts.append(attempt)
        try:
            reply = self.llm.generate(system, user, schema)
            attempt["raw"] = reply.output.model_dump_json(indent=2)
            return reply
        except LLMError as e:
            attempt |= {"error": str(e), "raw": e.raw, "retryable": e.retryable}
            raise
        finally:
            attempt["seconds"] = time.perf_counter() - started


def highlight(text: str, terms: set[str]) -> list[tuple[str, bool]]:
    """Cut text into (piece, matches the query) pairs, using the index's own tokenizer."""
    pieces, end = [], 0
    for m in TOKEN.finditer(text):
        if terms.intersection(tokenize(m.group())):
            pieces += [(text[end : m.start()], False), (m.group(), True)]
            end = m.end()
    pieces.append((text[end:], False))
    return [p for p in pieces if p[0]]


class Debugger:
    def __init__(
        self,
        slice_dir: Path,
        questions: Path | None = None,
        connect: Callable[[str], LLM] = connect,
    ):
        self.slice_dir, self.connect = slice_dir, connect
        self.documents = {d["doc_id"]: d for d in rows(slice_dir / "documents.jsonl")}
        self.passages = load(slice_dir)
        self.extra = {
            c["chunk_id"]: {"kind": c.get("kind", "text"), "tokens": c.get("tokens")}
            for c in rows(slice_dir / "chunks.jsonl")
        }
        self.search = KeywordSearch(self.passages)
        self.row = {chunk_id: i for i, chunk_id in enumerate(self.search.index.ids)}
        self.by_document: dict[str, list[Passage]] = defaultdict(list)
        for p in self.passages:
            self.by_document[p.doc_id].append(p)
        self.library = Library(slice_dir, self.passages)
        loaded = load_questions(questions) if questions and questions.exists() else []
        self.questions = {q.id: q for q in loaded}
        self.holders = {q.id: self._holders(q) for q in loaded}

    def _holders(self, question: Question) -> list[list[str]]:
        """For each piece of evidence, the chunks that hold it."""
        found = []
        for e in question.evidence:
            one = Question(question.id, question.type, "", "", [e])
            found.append(list(relevant_chunks(one, map(asdict, self.by_document[e.doc_id]))))
        return found

    # Search

    def terms(self, query: str) -> list[dict]:
        index, total = self.search.index, len(self.passages)
        result = []
        for term, count in Counter(tokenize(query)).items():
            row = index.vocab.get(term)
            df = 0 if row is None else int(index.starts[row + 1] - index.starts[row])
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5)) if df else 0.0
            result.append({"term": term, "count": count, "passages": df, "idf": idf})
        return sorted(result, key=lambda t: -t["idf"])

    def contributions(self, query: str, chunk_id: str) -> dict[str, float]:
        """How much each query term adds to a passage's score. They sum to the score."""
        index, doc, parts = self.search.index, self.row[chunk_id], {}
        for term, count in Counter(tokenize(query)).items():
            row = index.vocab.get(term)
            if row is None:
                continue
            start, stop = index.starts[row], index.starts[row + 1]
            at = start + np.searchsorted(index.postings[start:stop], doc)
            if at < stop and index.postings[at] == doc:
                parts[term] = count * float(index.weights[at])
        return dict(sorted(parts.items(), key=lambda p: -p[1]))

    def evidence(self, question: Question, scores: np.ndarray) -> list[dict]:
        """Where search ranks each piece of evidence, however deep. No rank: it never matches."""
        result = []
        for e, holders in zip(question.evidence, self.holders[question.id], strict=True):
            ranks = {}
            for chunk_id in holders:
                own, at = scores[self.row[chunk_id]], self.row[chunk_id]
                if own > 0:
                    ahead = np.count_nonzero(scores > own) + np.count_nonzero(scores[:at] == own)
                    ranks[chunk_id] = int(ahead) + 1
            document = self.documents.get(e.doc_id)
            result.append(
                {
                    "doc_id": e.doc_id,
                    "document": document_name(document) if document else e.doc_id,
                    "page": e.page,
                    "quote": e.quote,
                    "chunks": holders,
                    "rank": min(ranks.values(), default=None),
                }
            )
        return result

    def describe(self, p: Passage) -> dict:
        standard = self.documents[p.doc_id].get("standard") or {}
        return {
            **asdict(p),
            **self.extra[p.chunk_id],
            "superseded": standard.get("current") is False,
        }

    # One question, start to finish

    def run(
        self,
        question: str,
        model: str,
        k: int = 8,
        depth: int = 20,
        question_id: str = "",
        generate: bool = True,
    ) -> dict:
        started = time.perf_counter()
        hits = self.search.index.search(question, max(k, depth))
        search_seconds = time.perf_counter() - started
        terms = self.terms(question)
        wanted = {t["term"] for t in terms}
        passages = [self.search.passages[chunk_id] for chunk_id, _ in hits]
        test = self.questions.get(question_id)
        if test and test.question != question:
            test = None  # the text was edited, so the reference answer no longer applies
        holding = {c for chunks in self.holders[test.id] for c in chunks} if test else set()
        trace = {
            "question": question,
            "question_id": test.id if test else "",
            "k": k,
            "model": model,
            "search": self.search.name,
            "search_seconds": search_seconds,
            "terms": terms,
            "passages": [
                {
                    **self.describe(p),
                    "rank": rank,
                    "score": value,
                    "sent": rank <= k,
                    "evidence": p.chunk_id in holding,
                    "terms": self.contributions(question, p.chunk_id),
                    "pieces": highlight(p.text, wanted),
                }
                for rank, (p, (_, value)) in enumerate(zip(passages, hits, strict=True), 1)
            ],
            "expected": None,
            "call": None,
            "answer": None,
            "score": None,
            "error": "",
        }
        if test:
            trace["expected"] = {
                "type": test.type,
                "answer": test.answer,
                "verdict": test.verdict,
                "facts": test.facts,
                "evidence": self.evidence(test, self.search.index.scores(question)),
            }
        if generate:
            self._generate(trace, question, passages[:k], model, search_seconds, test)
        return trace

    def _generate(self, trace, question, passages, model, search_seconds, test) -> None:
        recorder = None
        try:
            llm = self.connect(model)
            # Sit inside the retry wrapper when there is one, so each attempt is recorded.
            if hasattr(llm, "llm"):
                recorder = llm.llm = Recorder(llm.llm)
            else:
                recorder = llm = Recorder(llm)
            answer = Answerer(self.search, llm).ask_over(question, passages, search_seconds)
        except (LLMError, ValueError) as e:  # ValueError: unknown provider or missing key
            trace["error"] = str(e)
        else:
            sent = {p.chunk_id: n for n, p in enumerate(passages, 1)}
            trace["answer"] = {
                "text": answer.text,
                "answered": answer.answered,
                "supported": answer.supported,
                "problems": answer.problems,
                "verdict": answer.verdict,
                "citations": [sent[p.chunk_id] for p in answer.citations],
                "invalid_citations": answer.invalid_citations,
                "model": answer.model,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                "llm_seconds": answer.llm_seconds,
            }
            if test:
                trace["score"] = score(test, answer)
        if recorder:
            trace["call"] = {
                "system": recorder.system,
                "user": recorder.user,
                "attempts": recorder.attempts,
            }

    # The rest of the page

    def question_list(self) -> list[dict]:
        return [
            {
                "id": q.id,
                "type": q.type,
                "question": q.question,
                "answer": q.answer,
                "verdict": q.verdict,
                "evidence": self.evidence(q, self.search.index.scores(q.question)),
            }
            for q in self.questions.values()
        ]

    def document_list(self) -> list[dict]:
        return [
            {
                "doc_id": doc_id,
                "name": document_name(d),
                "source": d.get("source", ""),
                "date": d.get("date", ""),
                "pages": d.get("pages", 0),
                "empty_pages": d.get("empty_pages", 0),
                "chunks": len(self.by_document.get(doc_id, ())),
                "duplicate_of": d.get("duplicate_of", ""),
                "superseded": (d.get("standard") or {}).get("current") is False,
            }
            for doc_id, d in self.documents.items()
        ]

    def document(self, doc_id: str) -> dict:
        chunks = self.by_document.get(doc_id, ())
        return {
            "record": self.documents[doc_id],
            "name": document_name(self.documents[doc_id]),
            "chunks": [self.describe(p) for p in chunks],
            "references": self.references(doc_id),
        }

    def references(self, doc_id: str) -> dict | None:
        """What it cites and what cites it. None if rag-references has not been run."""
        links, doc_id = self.library.links, self.library.original(doc_id)
        if not links:
            return None
        return {
            "cites": [asdict(link) for link in links.cites(doc_id)],
            "cited_by": [asdict(link) for link in links.cited_by(doc_id)],
        }

    def summarise(self, doc_id: str, model: str) -> dict:
        llm = self.connect(model)
        summary, kept = self.library.summary(doc_id, llm, llm)
        return {**asdict(summary), "kept": kept}

    def summary(self) -> dict:
        path = self.slice_dir / "summary.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def saved_runs(folder: Path) -> list[dict]:
    """Result files that rag-answers wrote, newest first."""
    files = [p for p in folder.glob("*.jsonl") if p.is_file()] if folder.is_dir() else []
    runs = []
    for path in sorted(files, key=lambda p: -p.stat().st_mtime):
        summary = path.with_suffix(".summary.json")
        runs.append(
            {
                "name": path.stem,
                "rows": list(rows(path)),
                "summary": json.loads(summary.read_text(encoding="utf-8"))
                if summary.exists()
                else None,
            }
        )
    return runs
