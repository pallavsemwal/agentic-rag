"""rag-debug: serve the debugging page on this computer only.

Settings are those of the API (RAG_MODEL, RAG_SLICE, RAG_PASSAGES and the provider keys), read
from the environment or from a .env file in the current folder.
"""

import argparse
import os
import threading
import webbrowser
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..llm import PROVIDERS, LLMError
from .trace import Debugger, saved_runs

PAGE = Path(__file__).with_name("index.html")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    question_id: str = ""
    model: str = Field(max_length=200)
    k: int = Field(default=8, ge=1, le=50)
    depth: int = Field(default=20, ge=1, le=100)
    generate: bool = True


class Summarise(BaseModel):
    model: str = Field(max_length=200)


def providers() -> list[dict]:
    """Which providers could be used now. Says whether a key is set, never what it is."""
    keys = {"anthropic": "ANTHROPIC_API_KEY"} | {n: s.key for n, s in PROVIDERS.items()}
    return [
        {"name": name, "key": key, "ready": not key or bool(os.environ.get(key))}
        for name, key in keys.items()
    ]


def create_app(debugger: Debugger, runs: Sequence[Path] = ()) -> FastAPI:
    app = FastAPI(title="RAG debugger", docs_url=None, redoc_url=None)
    history: deque[dict] = deque(maxlen=100)
    count = 0
    lock = threading.Lock()

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status() -> dict:
        index = debugger.search.index
        return {
            "slice": str(debugger.slice_dir),
            "documents": len(debugger.documents),
            "passages": len(debugger.passages),
            "terms": len(index.vocab),
            "search": {"name": debugger.search.name, "k1": index.k1, "b": index.b},
            "model": os.environ.get("RAG_MODEL", "local:qwen3-4b"),
            "k": int(os.environ.get("RAG_PASSAGES", "8")),
            "providers": providers(),
            "ingest": debugger.summary(),
        }

    @app.get("/api/models")
    def models(provider: str) -> list[str]:
        """Ask a provider which models it serves. This also shows whether it can be reached."""
        if provider not in PROVIDERS:
            raise HTTPException(404, f"{provider} has no model list here; type a model name")
        service = PROVIDERS[provider]
        base = os.environ.get(service.url, "") if service.url else ""
        key = os.environ.get(service.key, "") if service.key else ""
        try:
            response = httpx.get(
                (base or service.base_url) + "models",
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=10,
            )
            response.raise_for_status()
            found = [m["id"].removeprefix("models/") for m in response.json()["data"]]
        except httpx.HTTPStatusError as e:
            raise HTTPException(502, f"{provider}: HTTP {e.response.status_code}") from e
        except httpx.HTTPError as e:
            raise HTTPException(502, f"{provider} cannot be reached: {type(e).__name__}") from e
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(502, f"{provider}: unexpected model list") from e
        return [f"{provider}:{m}" for m in sorted(found)]

    @app.post("/api/ask")
    def ask(body: Ask) -> dict:
        nonlocal count
        trace = debugger.run(**body.model_dump())
        with lock:
            count += 1
            trace["id"] = count
            history.appendleft(trace)
        return trace

    @app.get("/api/history")
    def past() -> list[dict]:
        with lock:
            return list(history)

    @app.get("/api/questions")
    def questions() -> list[dict]:
        return debugger.question_list()

    @app.get("/api/runs")
    def results() -> list[dict]:
        return [run for folder in runs for run in saved_runs(folder)]

    @app.get("/api/documents")
    def documents() -> list[dict]:
        return debugger.document_list()

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str) -> dict:
        if doc_id not in debugger.documents:
            raise HTTPException(404, "No such document")
        return debugger.document(doc_id)

    @app.post("/api/documents/{doc_id}/summary")
    def summary(doc_id: str, body: Summarise) -> dict:
        if doc_id not in debugger.documents:
            raise HTTPException(404, "No such document")
        try:
            return debugger.summarise(doc_id, body.model)
        except (LLMError, ValueError) as e:  # ValueError: no text, unknown provider, missing key
            raise HTTPException(502, str(e)) from e

    return app


def read_env(path: Path) -> None:
    """Take KEY=value lines from a .env file. What is already in the environment wins."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-debug", description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--questions", type=Path, default=Path("eval/questions-60.jsonl"))
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()
    read_env(Path(".env"))
    slice_dir = Path(os.environ.get("RAG_SLICE", "data/ingest/slice-1000"))
    if not (slice_dir / "chunks.jsonl").exists():
        raise SystemExit(f"No parsed documents in {slice_dir}. The README says how to get them.")
    print(f"Indexing {slice_dir}, about ten seconds...", flush=True)
    recorded = sorted(Path("eval/results").glob("*"), reverse=True)
    app = create_app(Debugger(slice_dir, args.questions), [Path("data/runs"), *recorded])
    address = f"http://localhost:{args.port}"
    print(f"Open {address}   (Ctrl+C stops it)", flush=True)
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [address]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
