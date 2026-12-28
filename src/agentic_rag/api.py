"""HTTP API: POST /ask returns a cited answer, POST /check compares a report with a requirement,
GET /health says whether it is ready.

GET /documents finds documents by number or title. POST /documents/{id}/summary summarises one and
GET /documents/{id}/references says what it cites and what cites it. POST /summarize joins what
several documents say on a topic, GET /references?number=MIL-STD-461 finds who cites a document.

Settings come from the environment: RAG_MODEL ("provider:model"), RAG_SLICE and RAG_PASSAGES.
Search is by keyword unless RAG_VECTORS names a folder of vectors written by neural.py; then it is
hybrid with the reranker RAG_RERANKER, which needs the `neural` dependency group.
Of a standard, only the revision that the question means is searched (rag/revisions.py);
RAG_REVISIONS=0 searches all of them.
The agent splits a question into searches where that helps, and searches once more if the answer has
a problem. It was measured with hybrid search, Gemini and a reviewer, see docs/step-7-agent.md.
RAG_AGENT=0 answers from one search instead.
RAG_REVIEWER ("provider:model") names the model that reads each answer a second time. Without it, the
agent uses RAG_MODEL, and a single search has no second reading. RAG_REVIEWER=none turns it off.
"""

import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .agent import Agent, Outcome
from .compliance.check import check_twice
from .library import Library
from .llm import LLMError, connect
from .rag.answer import Answerer
from .rag.hybrid import from_folder
from .rag.passages import KeywordSearch, Passage, load
from .rag.revisions import Register, RevisionSearch
from .rag.summary import SinglePrompt

logger = logging.getLogger("agentic_rag.api")
CHECK_PASSAGES = 8


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Check(Ask):
    report: str | None = Field(
        default=None, max_length=20_000, description="Report text to check, if it is not indexed"
    )


class Citation(BaseModel):
    document: str
    section: list[str]
    first_page: int
    last_page: int
    url: str
    text: str


class Answered(BaseModel):
    answer: str
    answered: bool
    supported: bool = Field(description="Answered, with a valid citation and no problem")
    problems: list[str] = Field(description="What the checks found, empty if nothing")
    verdict: str
    citations: list[Citation]
    model: str
    searches: list[str] = Field(description="Queries that were searched")
    search_seconds: float
    llm_seconds: float


class Checked(BaseModel):
    verdict: str = Field(description='"needs a person" if the two ways of checking disagree')
    reason: str
    warnings: list[str]
    passages: list[Citation] = Field(description="What was read, the submitted report left out")


class Topic(BaseModel):
    topic: str = Field(min_length=3, max_length=500)


class TopicPoint(BaseModel):
    text: str
    citations: list[Citation]


class TopicSummary(BaseModel):
    points: list[TopicPoint]
    dropped: list[tuple[str, str]] = Field(description="Points the checks removed, with the reason")
    documents: list[str] = Field(description="Every document that was read")


class DocumentRow(BaseModel):
    doc_id: str
    name: str
    date: str
    pages: int
    status: str = Field(description='"current" or "superseded" for a standard')
    url: str


class SummaryPoint(BaseModel):
    label: str = Field(description="about, method, result, requirement or limit")
    text: str
    pages: list[int]


class Summarised(BaseModel):
    document: DocumentRow
    points: list[SummaryPoint]
    dropped: list[tuple[str, str]] = Field(description="Points the checks removed, with the reason")
    reviewed: bool = Field(description="A second reading compared every point with its passages")
    passages: int
    passages_read: int = Field(description="Fewer than `passages` if the document was too long")
    model: str
    kept: bool = Field(description="Written for an earlier request")


class Place(BaseModel):
    chunk_id: str
    page: int
    quote: str
    url: str


class Reference(BaseModel):
    doc_id: str = Field(description="The other document, empty if it is not in the collection")
    name: str
    cited_as: str
    status: str = Field(
        description='Of the cited edition: "current", "superseded", "edition not held" or '
        '"no edition named"'
    )
    count: int = Field(description="Passages that cite it")
    places: list[Place]


class References(BaseModel):
    document: DocumentRow
    cites: list[Reference]
    cited_by: list[Reference]


def references(links) -> list[Reference]:
    return [Reference.model_validate(link, from_attributes=True) for link in links]


def citation(p: Passage) -> Citation:
    return Citation(
        document=p.document,
        section=p.path,
        first_page=p.first_page,
        last_page=p.last_page,
        url=p.url,
        text=p.text,
    )


def slice_folder() -> Path:
    return Path(os.environ.get("RAG_SLICE", "data/ingest/slice-1000"))


passages_of = lru_cache(maxsize=1)(load)  # search and the library share one copy


def library_from_environment() -> Library:
    return Library(slice_folder(), passages_of(slice_folder()))


def from_environment() -> Answerer | Agent:
    slice_dir = slice_folder()
    passages = passages_of(slice_dir)
    llm = connect(os.environ.get("RAG_MODEL", "local:qwen3-4b"))
    search = KeywordSearch(passages)
    if vectors := os.environ.get("RAG_VECTORS"):
        reranker = os.environ.get("RAG_RERANKER", "bge-reranker-v2-m3")
        search = from_folder(passages, Path(vectors), reranker)
    if os.environ.get("RAG_REVISIONS", "1") == "1":
        search = RevisionSearch(search, Register.load(slice_dir)).with_titles(passages)
    k = int(os.environ.get("RAG_PASSAGES", "8"))
    agent = os.environ.get("RAG_AGENT", "1") == "1"
    named = os.environ.get("RAG_REVIEWER")
    if named:
        reviewer = None if named == "none" else connect(named)
    else:
        reviewer = llm if agent else None
    if agent:
        return Agent(search, llm, reviewer, k=k)
    return Answerer(search, llm, k, reviewer)


def create_app(build=from_environment, build_library=library_from_environment) -> FastAPI:
    @asynccontextmanager
    async def start(app: FastAPI):
        app.state.answerer = build()
        app.state.library = build_library()
        yield

    app = FastAPI(title="Agentic RAG", lifespan=start)

    @app.get("/health")
    def health(request: Request) -> dict:
        answerer = request.app.state.answerer
        return {"status": "ok", "model": answerer.llm.name, "search": answerer.search.name}

    @app.post("/ask")
    def ask(body: Ask, request: Request) -> Answered:
        try:
            a = request.app.state.answerer.ask(body.question)
            searches = [body.question]
            if isinstance(a, Outcome):
                a, searches = a.answer, a.tried
        except LLMError as e:
            logger.error("LLM call failed: %s", e)
            raise HTTPException(503 if e.retryable else 502, "The language model failed") from e
        return Answered(
            answer=a.text,
            answered=a.answered,
            supported=a.supported,
            problems=a.problems,
            verdict=a.verdict,
            citations=[citation(p) for p in a.citations],
            model=a.model,
            searches=searches,
            search_seconds=a.search_seconds,
            llm_seconds=a.llm_seconds,
        )

    @app.post("/check")
    def check(body: Check, request: Request) -> Checked:
        answerer = request.app.state.answerer
        found = answerer.search.search(body.question, CHECK_PASSAGES)
        report = []
        if body.report:
            title = "Test report under review, submitted by the user"
            report = [Passage("report", "report", title, [], body.report, 1, 1, "")]
        try:
            f = check_twice(answerer.llm, body.question, [*report, *found])
        except LLMError as e:
            logger.error("LLM call failed: %s", e)
            raise HTTPException(503 if e.retryable else 502, "The language model failed") from e
        return Checked(
            verdict=f.verdict,
            reason=f.reason,
            warnings=f.warnings,
            passages=[citation(p) for p in found],
        )

    def failed(e: LLMError) -> HTTPException:
        logger.error("LLM call failed: %s", e)
        return HTTPException(503 if e.retryable else 502, "The language model failed")

    def library(request: Request, doc_id: str = "") -> Library:
        found = request.app.state.library
        if doc_id and doc_id not in found.documents:
            raise HTTPException(404, "No such document")
        return found

    def row(library: Library, doc_id: str) -> DocumentRow:
        return DocumentRow.model_validate(library.found(doc_id), from_attributes=True)

    def links(library: Library):
        if not library.links:
            raise HTTPException(503, "References are not extracted yet: run rag-references")
        return library.links

    @app.get("/documents")
    def documents(
        request: Request,
        q: Annotated[str, Query(min_length=2, max_length=300)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> list[DocumentRow]:
        found = library(request).find(q, limit)
        return [DocumentRow.model_validate(f, from_attributes=True) for f in found]

    @app.post("/documents/{doc_id}/summary")
    def summary(doc_id: str, request: Request) -> Summarised:
        lib, answerer = library(request, doc_id), request.app.state.answerer
        # The agent keeps its reviewer in the answerer it uses.
        reviewer = getattr(answerer, "answerer", answerer).reviewer
        try:
            s, kept = lib.summary(doc_id, answerer.llm, reviewer)
        except LLMError as e:
            raise failed(e) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return Summarised(
            document=row(lib, s.doc_id),
            points=[SummaryPoint(label=p.label, text=p.text, pages=p.pages) for p in s.points],
            dropped=s.dropped,
            reviewed=s.reviewed,
            passages=s.passages,
            passages_read=s.passages_read,
            model=s.model,
            kept=kept,
        )

    @app.get("/documents/{doc_id}/references")
    def document_references(doc_id: str, request: Request, superseded: bool = False) -> References:
        lib = library(request, doc_id)
        doc_id, found = lib.original(doc_id), links(lib)
        return References(
            document=row(lib, doc_id),
            cites=references(found.cites(doc_id)),
            cited_by=references(found.cited_by(doc_id, superseded)),
        )

    @app.get("/references")
    def who_cites(
        request: Request,
        number: Annotated[str, Query(min_length=3, max_length=100)],
        superseded: bool = False,
    ) -> list[Reference]:
        return references(links(library(request)).citing(number, superseded))

    @app.post("/summarize")
    def summarize(body: Topic, request: Request) -> TopicSummary:
        answerer = request.app.state.answerer
        try:
            s = SinglePrompt(answerer.search, answerer.llm).summarise(body.topic)
        except LLMError as e:
            raise failed(e) from e
        return TopicSummary(
            points=[
                TopicPoint(text=p.text, citations=[citation(c) for c in p.passages])
                for p in s.points
            ],
            dropped=s.dropped,
            documents=list(dict.fromkeys(p.document for p in s.passages)),
        )

    return app


app = create_app()
