"""Grow the corpus without keeping its PDFs: download one, parse it, store the text, delete it.

    python -m agentic_rag.ingest.stream choose --size 9400    write the list of new reports
    python -m agentic_rag.ingest.stream fetch --want 9000     may be stopped and run again
    python -m agentic_rag.ingest.stream build --out slice-10000

10,000 documents are about 26 GB of PDFs but only about 1 GB of parsed text. The manifest keeps
the address and the hash of every file, so any PDF can be fetched again.
"""

import argparse
import gzip
import json
import random
import shutil
import time
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from ..corpus import manifest, ntrs
from ..corpus.download import fetch
from ..corpus.http import PoliteClient
from .model import ParsedDocument
from .pipeline import build, key, parse_file

SAVE_EVERY = 100  # documents in one file of parsed text


def choose(data: Path, name: str, size: int, seed: int, known: set[str]) -> int:
    """A random sample of the usable reports since 2000, without those that we already have."""
    usable = [r for r in ntrs.records(data / "metadata", 2000, 2026) if ntrs.is_usable(r)]
    new = [r for r in usable if str(r["id"]) not in known]
    docs = [ntrs.to_document(r, "ntrs-mix") for r in random.Random(seed).sample(new, size)]
    manifest.write(data / "manifests" / f"{name}.jsonl", docs)
    return len(docs)


def load_parsed(folder: Path) -> Iterator[ParsedDocument]:
    for path in sorted(folder.glob("part-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield ParsedDocument.from_dict(json.loads(line))


def build_slice(
    data: Path, name: str, base: Path, known: Path, out: Path, repeat_heading: bool = False
) -> dict:
    """The documents of a smaller slice, in the same order, followed by the new ones."""
    by_key: dict[str, manifest.Document] = {}
    for source in ("standards", "ntrs-pairs", "ntrs-mix"):
        for doc in manifest.read(known / f"{source}.jsonl"):
            if doc.status == "ok":
                by_key.setdefault(key(doc), doc)
    with (base / "parsed.jsonl").open(encoding="utf-8") as f:
        parsed = {d.doc_id: d for d in map(ParsedDocument.from_dict, map(json.loads, f))}
    by_key = {k: by_key[k] for k in parsed}
    new = {d.doc_id: d for d in manifest.read(data / "manifests" / f"{name}.jsonl")}
    failures = {k: d.error for k, d in new.items() if d.status == "failed"}
    for d in load_parsed(data / "ingest" / "parsed" / name):
        parsed[d.doc_id], by_key[d.doc_id] = d, new[d.doc_id]
    return build(by_key, parsed, out, failures, repeat_heading=repeat_heading)


class Stream:
    """`copy_to` gets each finished file as well, for a machine whose disk may disappear."""

    def __init__(self, data: Path, name: str, copy_to: Path | None = None, max_pages: int = 300):
        self.data, self.max_pages, self.copy_to = data, max_pages, copy_to
        self.list = data / "manifests" / f"{name}.jsonl"
        self.folder = data / "ingest" / "parsed" / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.docs = manifest.read(self.list)
        self.waiting: list[tuple[manifest.Document, Future]] = []
        self.ready: list[tuple[manifest.Document, dict]] = []
        self.pool = ProcessPoolExecutor(2)

    def save(self) -> None:
        """The text is written before the manifest calls it done, so a stop loses no document."""
        if self.ready:
            number = len(list(self.folder.glob("part-*.jsonl.gz")))
            path = self.folder / f"part-{number:04}.jsonl.gz"
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                for _, parsed in self.ready:
                    f.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            tmp.replace(path)
            for doc, _ in self.ready:
                doc.status = "ok"
            self.ready = []
            if self.copy_to:
                self.copy_to.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, self.copy_to)
        manifest.write(self.list, self.docs)
        if self.copy_to:
            shutil.copy(self.list, self.copy_to)

    def collect(self, at_most: int) -> None:
        """Take parsed documents from the workers until `at_most` are still waiting."""
        while self.waiting and (len(self.waiting) > at_most or self.waiting[0][1].done()):
            doc, future = self.waiting.pop(0)
            try:
                _, parsed, error = future.result()
            except BrokenProcessPool:  # one PDF crashed the parser: try the others alone
                self.pool = ProcessPoolExecutor(2)
                again, self.waiting = self.waiting, []
                parsed, error = None, "the parser crashed"
                for other, _ in again:
                    self.submit(other)
            if parsed is None:
                doc.status, doc.error = "failed", error
            else:
                self.ready.append((doc, parsed))
            (self.data / doc.path).unlink(missing_ok=True)

    def submit(self, doc: manifest.Document) -> None:
        job = (str(self.data / doc.path), doc.doc_id, self.max_pages)
        self.waiting.append((doc, self.pool.submit(parse_file, job)))

    def run(self, client: PoliteClient, want: int, seconds: float) -> dict:
        end = time.monotonic() + seconds
        have = sum(d.status == "ok" for d in self.docs)
        for doc in self.docs:
            if have + len(self.ready) + len(self.waiting) >= want or time.monotonic() > end:
                break
            if doc.status != "pending":
                continue
            fetch(client, doc, self.data)
            if doc.status == "ok":
                doc.status = "pending"  # until its text is saved
                self.submit(doc)
            self.collect(at_most=6)
            if len(self.ready) >= SAVE_EVERY:
                have += len(self.ready)
                self.save()
        self.collect(at_most=0)
        self.save()
        self.pool.shutdown()
        counts = {s: sum(d.status == s for d in self.docs) for s in ("ok", "failed", "pending")}
        return counts | {"bytes": sum(d.size for d in self.docs)}


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-grow")
    parser.add_argument("command", choices=["choose", "fetch", "build"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--name", default="ntrs-mix-10000")
    parser.add_argument("--known", type=Path, default=Path("manifests/slice-1000"))
    parser.add_argument("--size", type=int, default=9400)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--want", type=int, default=9000)
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument("--copy-to", type=Path)
    parser.add_argument("--base", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--out", default="slice-10000")
    parser.add_argument("--repeat-heading", action="store_true", help="see ingest/chunk.py")
    args = parser.parse_args()
    if args.command == "choose":
        known = {d.doc_id for p in args.known.glob("*.jsonl") for d in manifest.read(p)}
        print(choose(args.data, args.name, args.size, args.seed, known))
    elif args.command == "build":
        out = args.data / "ingest" / args.out
        print(
            json.dumps(
                build_slice(args.data, args.name, args.base, args.known, out, args.repeat_heading),
                indent=1,
            )
        )
    else:
        stream = Stream(args.data, args.name, args.copy_to)
        print(json.dumps(stream.run(PoliteClient(), args.want, args.minutes * 60)))


if __name__ == "__main__":
    main()
