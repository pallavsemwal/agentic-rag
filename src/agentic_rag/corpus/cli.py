"""Command line: metadata -> manifest -> download."""

import argparse
import json
import random
from pathlib import Path

from . import download, manifest, ntrs, standards
from .http import PoliteClient

SCAN_YEARS = range(1960, 2000, 5)
MODERN_YEARS = range(2000, 2027)
CONFIRMED_PAIRS = frozenset(
    [
        "20205000464",
        "20205004278",
        "20205004279",
        "20205004281",
        "20205004286",
        "20205004290",
        "20205004294",
        "20205004299",
        "20205004300",
        "20170000253",
        "20180000707",
        "20200001449",
        "20205004068",
        "20205004139",
        "20210018713",
        "20240014834",
        "20205001984",
        "20140017857",
        "20210020774",
    ]
)
# Six of them were uploaded as Office files, so NASA has their text but no PDF.
TEXT_ONLY = frozenset(
    ["20205004278", "20205004281", "20205004286", "20205004290", "20205004299", "20205004300"]
)


def build_ntrs(data: Path, name: str, size: int, seed: int) -> list[manifest.Document]:
    first, last = (1960, 1999) if name == "ntrs-scans" else (2000, 2026)
    usable = [r for r in ntrs.records(data / "metadata", first, last) if ntrs.is_usable(r)]
    if name == "ntrs-mix":  # random, so report types keep their natural proportions
        rng = random.Random(seed)
        return [ntrs.to_document(r, name) for r in rng.sample(usable, size)]
    if name == "ntrs-pairs":  # reports confirmed in step 1 to state a limit and a result
        return [
            ntrs.to_document(r, name, ".txt" if str(r["id"]) in TEXT_ONLY else ".pdf")
            for r in usable
            if str(r["id"]) in CONFIRMED_PAIRS
        ]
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
    names = [
        "ntrs-mix",
        "ntrs-pairs",
        "ntrs-modern",
        "ntrs-scans",
        "ntrs-verification",
        "standards",
    ]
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
