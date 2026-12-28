"""Run ingestion over a slice of the corpus and write documents, chunks and a summary."""

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..corpus.manifest import Document
from . import chunk, duplicates, pdfium, plaintext, revisions
from .model import ParsedDocument


def key(doc: Document) -> str:
    """Several files share a standard's number, so the file name is part of the key."""
    return Path(doc.path).stem if doc.source == "standards" else doc.doc_id


def parse_file(job: tuple[str, str, int | None]) -> tuple[str, dict | None, str]:
    path, doc_id, max_pages = job
    try:
        parser = plaintext if path.endswith(".txt") else pdfium
        return doc_id, parser.parse(Path(path), doc_id, max_pages).to_dict(), ""
    except Exception as error:  # noqa: BLE001 - one broken PDF must not stop a thousand good ones
        return doc_id, None, f"{type(error).__name__}: {error}"


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(
    data: Path, docs: list[Document], out: Path, workers: int = 4, max_pages: int = 300
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    docs = [d for d in docs if d.status == "ok"]
    by_key = {key(d): d for d in docs}
    # Standards are what reports get checked against, so they are never cut short.
    jobs = [
        (str(data / d.path), k, None if d.source == "standards" else max_pages)
        for k, d in by_key.items()
    ]
    jobs.sort(key=lambda job: -Path(job[0]).stat().st_size)
    started = time.perf_counter()
    parsed: dict[str, ParsedDocument] = {}
    failures: dict[str, str] = {}
    with ProcessPoolExecutor(workers) as pool:
        for doc_id, result, error in pool.map(parse_file, jobs):
            if result is None:
                failures[doc_id] = error
            else:
                parsed[doc_id] = ParsedDocument.from_dict(result)
    parse_seconds = time.perf_counter() - started
    return build(by_key, parsed, out, failures, parse_seconds)


def build(
    by_key: dict[str, Document],
    parsed: dict[str, ParsedDocument],
    out: Path,
    failures: dict[str, str],
    parse_seconds: float = 0,
    repeat_heading: bool = False,
) -> dict:
    """Everything after parsing: revisions, duplicates, chunks and the files of the slice."""
    out.mkdir(parents=True, exist_ok=True)
    parsed = {k: parsed[k] for k in by_key if k in parsed}

    found = {}
    for k, doc in parsed.items():
        if by_key[k].source == "standards":
            first = " ".join(b.text for b in doc.blocks if b.page == 1)
            extra = by_key[k].extra
            found[k] = revisions.read_revision(
                k, extra["number"], first, extra.get("file_name", "")
            )
    listed = {k for k in found if not by_key[k].extra["superseded"]}
    revisions.link_revisions(list(found.values()), listed)

    def may_merge(a: str, b: str) -> bool:
        if a in found and b in found:
            return found[a].number == found[b].number and found[a].order() == found[b].order()
        return a not in found and b not in found

    # A document listed as current, then the longer one, is the copy that stays.
    order = sorted(parsed, key=lambda k: (not (k in found and found[k].current), -parsed[k].pages))
    groups = duplicates.find_duplicates({k: parsed[k].text() for k in order}, may_merge)
    duplicate_of = {other: group[0] for group in groups for other in group[1:]}

    chunks, rows = [], []
    for k, doc in parsed.items():
        record = by_key[k]
        row = {
            "doc_id": k,
            "record_ids": [record.doc_id],
            "title": record.title,
            "source": record.source,
            "date": record.date,
            "doc_type": record.doc_type,
            "url": record.urls[0] if record.urls else "",
            "path": record.path,
            "pages": doc.pages,
            "pages_read": doc.pages_read,
            "empty_pages": doc.empty_pages,
            "duplicate_of": duplicate_of.get(k, ""),
        }
        if k in found:
            r = found[k]
            row["standard"] = {
                "number": r.number,
                "revision": r.label,
                "approved": r.approved,
                "current": r.current,
                "draft": r.draft,
                "supersedes": r.supersedes,
                "superseded_by": r.superseded_by,
                "stated": r.stated,
            }
        for other, original in duplicate_of.items():
            if original == k:
                row["record_ids"].append(by_key[other].doc_id)
        rows.append(row)
        if k not in duplicate_of:
            chunks.extend(chunk.chunk_document(doc, repeat_heading=repeat_heading))
    write_jsonl(out / "documents.jsonl", rows)
    write_jsonl(out / "parsed.jsonl", (d.to_dict() for d in parsed.values()))
    write_jsonl(out / "chunks.jsonl", (c.to_dict() for c in chunks))

    tokens = sorted(c.tokens for c in chunks if c.kind == "text")
    pages = sum(d.pages_read for d in parsed.values())
    figures = [f for d in parsed.values() for f in d.figures]
    summary = {
        "documents": len(parsed),
        "failed": failures,
        "pages": pages,
        "pages_per_second": round(pages / parse_seconds, 1) if parse_seconds else None,
        "cut_at_page_cap": sum(d.pages_read < d.pages for d in parsed.values()),
        "empty_pages": sum(d.empty_pages for d in parsed.values()),
        "documents_without_text": sum(len(d.text()) < 500 for d in parsed.values()),
        "documents_without_headings": sum(
            not any(b.kind == "heading" for b in d.blocks) for d in parsed.values()
        ),
        "duplicates_removed": len(duplicate_of),
        "duplicate_groups": groups,
        "chunks": dict(Counter(c.kind for c in chunks)),
        "text_chunk_tokens": {
            f"p{q}": tokens[min(len(tokens) - 1, len(tokens) * q // 100)] for q in (10, 50, 90, 99)
        }
        if tokens
        else {},
        "figures": len(figures),
        "figures_with_box": sum(f.box is not None for f in figures),
        "figures_with_mentions": sum(bool(f.mentions) for f in figures),
        "standards": len(found),
        "standards_current": sum(r.current for r in found.values()),
        "standards_linked": sum(bool(r.supersedes or r.superseded_by) for r in found.values()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
