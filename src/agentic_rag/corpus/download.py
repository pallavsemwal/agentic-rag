"""Download the documents in a manifest. Safe to stop and run again."""

from pathlib import Path

import httpx

from . import manifest, ntrs
from .http import PoliteClient


def run(client: PoliteClient, manifest_path: Path, data: Path) -> dict[str, int]:
    docs = manifest.read(manifest_path)
    for i, doc in enumerate(docs):
        if doc.status == "ok" and (data / doc.path).exists():
            continue
        if not doc.urls:
            continue
        fetch(client, doc, data)
        if i % 10 == 0:
            manifest.write(manifest_path, docs)
    manifest.write(manifest_path, docs)
    return {s: sum(d.status == s for d in docs) for s in ("ok", "failed", "pending")}


def fetch(client: PoliteClient, doc: manifest.Document, data: Path) -> None:
    is_text = doc.path.endswith(".txt")
    tried: list[str] = []
    doc.status, doc.error = "failed", ""
    queue = list(doc.urls)
    looked_up = not doc.source.startswith("ntrs")
    while queue or not looked_up:
        if not queue:
            looked_up = True
            queue = [u for u in ntrs.lookup_urls(client, doc.doc_id, is_text) if u not in tried]
            continue
        url = queue.pop(0)
        tried.append(url)
        try:
            response = client.get(url)
        except httpx.HTTPError as exc:
            doc.error = type(exc).__name__
            continue
        if response.status_code != 200:
            doc.error = f"HTTP {response.status_code}"
            continue
        content = response.content
        if not is_text and b"%PDF" not in content[:1024]:
            doc.error = "not a PDF"
            continue
        target = data / doc.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        doc.urls, doc.status, doc.error = [url], "ok", ""
        doc.sha256, doc.size = manifest.digest(content), len(content)
        return
