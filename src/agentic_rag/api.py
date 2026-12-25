"""HTTP API: POST /ask returns a cited answer, GET /health says whether it is ready.

Settings come from the environment: RAG_MODEL ("provider:model"), RAG_SLICE and RAG_PASSAGES.
Search is by keyword unless RAG_VECTORS names a folder of vectors written by neural.py; then it is
hybrid with the reranker RAG_RERANKER, which needs the `neural` dependency group.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .llm import LLMError, connect
from .rag.answer import Answerer
from .rag.hybrid import from_folder
from .rag.passages import KeywordSearch, load

logger = logging.getLogger("agentic_rag.api")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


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
    supported: bool = Field(description="Answered, with at least one valid citation")
    verdict: str
    citations: list[Citation]
    model: str
    search_seconds: float
    llm_seconds: float


def from_environment() -> Answerer:
    passages = load(Path(os.environ.get("RAG_SLICE", "data/ingest/slice-1000")))
    llm = connect(os.environ.get("RAG_MODEL", "local:qwen3-4b"))
    search = KeywordSearch(passages)
    if vectors := os.environ.get("RAG_VECTORS"):
        reranker = os.environ.get("RAG_RERANKER", "bge-reranker-v2-m3")
        search = from_folder(passages, Path(vectors), reranker)
    return Answerer(search, llm, int(os.environ.get("RAG_PASSAGES", "8")))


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
        except LLMError as e:
            logger.error("LLM call failed: %s", e)
            raise HTTPException(503 if e.retryable else 502, "The language model failed") from e
        return Answered(
            answer=a.text,
            answered=a.answered,
            supported=a.supported,
            verdict=a.verdict,
            citations=[
                Citation(
                    document=p.document,
                    section=p.path,
                    first_page=p.first_page,
                    last_page=p.last_page,
                    url=p.url,
                    text=p.text,
                )
                for p in a.citations
            ],
            model=a.model,
            search_seconds=a.search_seconds,
            llm_seconds=a.llm_seconds,
        )

    return app


app = create_app()
