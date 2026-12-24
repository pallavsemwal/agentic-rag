"""The manifest: one JSON line per document, so a corpus can be rebuilt without storing PDFs."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    source: str
    title: str
    urls: list[str]  # tried in order
    path: str  # relative to the data directory
    date: str = ""
    doc_type: str = ""
    extra: dict = field(default_factory=dict)
    status: str = "pending"  # pending | ok | failed
    error: str = ""
    sha256: str = ""
    size: int = 0


def read(path: Path) -> list[Document]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [Document(**json.loads(line)) for line in f if line.strip()]


def write(path: Path, docs: Iterable[Document]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")
    tmp.replace(path)


def keep_progress(new: list[Document], old: list[Document]) -> list[Document]:
    """Rebuilding a manifest must not forget what has already been downloaded."""
    done = {(d.doc_id, d.path): d for d in old if d.status == "ok"}
    for doc in new:
        if previous := done.get((doc.doc_id, doc.path)):
            doc.urls, doc.status = previous.urls, previous.status
            doc.sha256, doc.size = previous.sha256, previous.size
    return new


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
