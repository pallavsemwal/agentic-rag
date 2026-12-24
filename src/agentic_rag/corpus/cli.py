"""Command line: metadata -> manifest -> download."""

import argparse
import json
from pathlib import Path

from . import download, manifest, ntrs, standards
from .http import PoliteClient

SCAN_YEARS = range(1960, 2000, 5)
MODERN_YEARS = range(2000, 2027)


def build_ntrs(data: Path, name: str, size: int, seed: int) -> list[manifest.Document]:
    first, last = (1960, 1999) if name == "ntrs-scans" else (2000, 2026)
    usable = [r for r in ntrs.records(data / "metadata", first, last) if ntrs.is_usable(r)]
    if name == "ntrs-verification":
        ranked = sorted(usable, key=lambda r: (-ntrs.verification_score(r), r["id"]))
        return [
            ntrs.to_document(r, name, ".txt")
            for r in ranked[:size]
            if ntrs.verification_score(r) > 0
        ]
    return [ntrs.to_document(r, name) for r in ntrs.stratified_sample(usable, size, seed)]


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-corpus")
    parser.add_argument("--data", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("metadata", help="download NTRS yearly metadata")
    names = ["ntrs-modern", "ntrs-scans", "ntrs-verification", "standards"]
    build = sub.add_parser("manifest", help="choose documents for a source")
    build.add_argument("source", choices=names)
    build.add_argument("--size", type=int, default=200)
    build.add_argument("--seed", type=int, default=7)
    get = sub.add_parser("download", help="download a source's documents")
    get.add_argument("source", choices=names)
    args = parser.parse_args()

    client = PoliteClient()
    if args.command == "metadata":
        failed = ntrs.fetch_metadata(client, [*SCAN_YEARS, *MODERN_YEARS], args.data / "metadata")
        print(json.dumps({"failed_years": failed}))
        return
    path = args.data / "manifests" / f"{args.source}.jsonl"
    if args.command == "manifest":
        if args.source == "standards":
            docs = standards.collect(client)
        else:
            docs = build_ntrs(args.data, args.source, args.size, args.seed)
        manifest.write(path, manifest.keep_progress(docs, manifest.read(path)))
        print(json.dumps({"source": args.source, "documents": len(docs)}))
    else:
        print(json.dumps({"source": args.source, **download.run(client, path, args.data)}))


if __name__ == "__main__":
    main()
