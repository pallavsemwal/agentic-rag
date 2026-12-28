"""Compare two ways of summarising a long document: rag-document-summaries --model ... --out ...

    whole   the model gets every passage
    picked  it gets 12,000 tokens, chosen by rag/document_summary.py

NTRS records come with an abstract that the authors or NASA wrote. A judge model lists its main
statements and says which of them each summary contains. The passages that hold the abstract are
taken out first, so that no summary can copy it. Standards have no such abstract, so for them only
the checks are counted.
"""

import argparse
import gzip
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..llm import LLM, LLMError, connect
from ..rag.document_summary import BUDGET, DocumentSummariser
from ..rag.passages import Passage, load, rows

WHOLE = 200_000  # tokens; the free Gemini tier allows 250,000 a minute
# The prompt was written while looking at these two, so they are not in the test.
SEEN = {"20010022739", "NASA-HDBK-5010-VOLUME_2__0"}
JUDGE = """\
You get the abstract of a document and two summaries, A and B, that were written without it.
List the main statements of the abstract, at most 8, each as one short sentence. Leave out \
background and how the paper is organised. For each one, copy the words of summary A that say the \
same, or write "none", then do so for summary B. Then say for each summary whether it conveys the \
statement: "yes" if it does in any wording, "partly" if it gives the subject but not the finding \
or value, "no" if it is missing."""

Conveys = Literal["yes", "partly", "no"]


class Statement(BaseModel):
    statement: str
    words_of_a: str
    a: Conveys
    words_of_b: str
    b: Conveys


class Statements(BaseModel):
    statements: list[Statement]


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def without_abstract(passages: list[Passage], abstract: str) -> list[Passage]:
    """Leaves out passages under an abstract heading and those that share its wording."""
    wanted = shingles(abstract)

    def holds(p: Passage) -> bool:
        shared = len(shingles(p.text) & wanted)
        return shared > 12 or any("abstract" in h.lower() for h in p.path)

    return [p for p in passages if not holds(p)]


def abstracts(metadata: Path, ids: set[str]) -> dict[str, str]:
    found = {}
    for path in sorted(metadata.glob("*.ndjson.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for record in map(json.loads, f):
                if str(record["id"]) in ids and len(record.get("abstract") or "") > 400:
                    found[str(record["id"])] = record["abstract"].strip()
    return found


def judge(llm: LLM, row: dict) -> list[tuple[str, str, str]]:
    """Each statement of the abstract, and whether the whole and the picked summary convey it."""
    ways = ["whole", "picked"]
    if zlib.crc32(row["doc_id"].encode()) % 2:  # which one is A must not matter
        ways.reverse()
    a, b = ("\n".join(f"- {p['text']}" for p in row[way]["points"]) for way in ways)
    user = f"Abstract:\n{row['abstract']}\n\nSummary A:\n{a}\n\nSummary B:\n{b}"
    result = []
    for s in llm.generate(JUDGE, user, Statements).output.statements:
        found = dict(zip(ways, (s.a, s.b), strict=True))
        result.append((s.statement, found["whole"], found["picked"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="provider:model, also reviews and judges")
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata"))
    parser.add_argument("--reports", type=int, default=14)
    parser.add_argument("--standards", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-again", action="store_true", help="judge the summaries in --out")
    args = parser.parse_args()
    llm = connect(args.model)
    if args.judge_again:
        results = list(rows(args.out))
        for r in results:
            r["statements"] = judge(llm, r) if r["abstract"] else []
        lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in results]
        args.out.write_text("".join(lines), encoding="utf-8")
        report(results)
        return
    by_document: dict[str, list[Passage]] = defaultdict(list)
    for p in load(args.slice):
        by_document[p.doc_id].append(p)
    size: dict[str, int] = defaultdict(int)
    for c in rows(args.slice / "chunks.jsonl"):
        size[c["doc_id"]] += c["tokens"]
    known = abstracts(args.metadata, set(by_document))
    # Only documents that have to be cut: a shorter one gives both ways the same passages.
    long = [d for d in by_document if d not in SEEN and BUDGET * 1.5 < size[d] < WHOLE]
    rng = random.Random(args.seed)
    current = {d["doc_id"] for d in rows(args.slice / "documents.jsonl")
               if (d.get("standard") or {}).get("current")}  # fmt: skip
    chosen = rng.sample([d for d in long if d in known], args.reports)
    chosen += rng.sample([d for d in long if d in current], args.standards)
    done = {r["doc_id"] for r in rows(args.out)} if args.out.exists() else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        for doc_id in chosen:
            if doc_id in done:
                continue
            abstract = known.get(doc_id, "")
            passages = by_document[doc_id]
            passages = without_abstract(passages, abstract) if abstract else passages
            try:
                whole = DocumentSummariser(llm, llm, WHOLE).summarise(passages)
                picked = DocumentSummariser(llm, llm, BUDGET).summarise(passages)
                row = {"doc_id": doc_id, "tokens": size[doc_id], "abstract": abstract}
                row |= {"whole": asdict(whole), "picked": asdict(picked)}
                row["statements"] = judge(llm, row) if abstract else []
            except LLMError as e:
                print(f"{doc_id}: {e}", flush=True)
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(doc_id, len(whole.points), len(picked.points), flush=True)
    report(list(rows(args.out)))


def report(results: list[dict]) -> None:
    statements = [s for r in results for s in r["statements"]]
    print(f"{len(results)} documents, {len(statements)} statements of abstracts")
    for i, way in enumerate(("whole", "picked"), 1):
        runs = [r[way] for r in results]
        dropped = [reason for r in runs for _, reason in r["dropped"]]
        print(
            f"{way}: {sum(len(r['points']) for r in runs)} points kept, "
            f"{sum(d.startswith('review') for d in dropped)} dropped by the review, "
            f"{sum(not d.startswith('review') for d in dropped)} by the rules; "
            f"statements conveyed: {dict(Counter(s[i] for s in statements))}; "
            f"{sum(r['input_tokens'] for r in runs) // len(runs)} tokens in, "
            f"{sum(r['llm_seconds'] for r in runs) / len(runs):.1f} s per document"
        )


if __name__ == "__main__":
    main()
