"""HTTP API: POST /ask returns a cited answer, POST /check compares a report with a requirement,
GET /health says whether it is ready.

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
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .agent import Agent, Outcome
from .compliance.check import check_twice
from .llm import LLMError, connect
from .rag.answer import Answerer
from .rag.hybrid import from_folder
from .rag.passages import KeywordSearch, Passage, load
from .rag.revisions import Register, RevisionSearch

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


def citation(p: Passage) -> Citation:
    return Citation(
        document=p.document,
        section=p.path,
        first_page=p.first_page,
        last_page=p.last_page,
        url=p.url,
        text=p.text,
    )


def from_environment() -> Answerer | Agent:
    slice_dir = Path(os.environ.get("RAG_SLICE", "data/ingest/slice-1000"))
    passages = load(slice_dir)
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


def create_app(build=from_environment) -> FastAPI:
    @asynccontextmanager
    async def start(app: FastAPI):
        app.state.answerer = build()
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

    return app


app = create_app()
