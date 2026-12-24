"""Command line: manifests -> parsed documents and chunks."""

import argparse
import json
from pathlib import Path

from ..corpus import manifest
from .pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-ingest")
    parser.add_argument("sources", nargs="+", help="manifest names, most important first")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", default="slice-1000")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-pages", type=int, default=300)
    args = parser.parse_args()

    docs, seen = [], set()
    for source in args.sources:
        for doc in manifest.read(args.data / "manifests" / f"{source}.jsonl"):
            if doc.status == "ok":
                name = doc.path if doc.source == "standards" else doc.doc_id
                if name not in seen:
                    seen.add(name)
                    docs.append(doc)
    docs = docs[: args.limit]
    summary = run(args.data, docs, args.data / "ingest" / args.out, args.workers, args.max_pages)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
