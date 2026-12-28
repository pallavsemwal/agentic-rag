"""Score compliance checks: rag-compliance --model <provider:model> --vectors ... --out <folder>

Two ways to decide, on the same passages:

    code     the model extracts limit and result, code converts and compares (compliance/check.py)
    direct   the model gives the verdict
    both     a verdict where the two agree, otherwise the case goes to a person

Two ways to get the passages:

    given    exactly the passages that hold the evidence: this tests reading and comparing
    search   8 passages from the revision-aware search: this tests the whole path

A synthetic report is always handed over, as a user would, and is never in the search index.
Real, synthetic and revision cases are scored apart, because they show different things.
The "real-2" cases were written after the first run on "real" had led to a change in the extraction,
so they are the fair test of that change. Three verdicts are possible, so always saying "pass" is not
a neutral guess: the errors that count most are failures that are passed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..compliance.check import check, check_twice, judge_directly
from ..llm import LLMError, connect
from ..rag.hybrid import from_folder
from ..rag.passages import Passage, load
from ..rag.revisions import Register, RevisionSearch
from .agent import Store, StoredLLM, StoredSearch
from .answers import mean
from .questions import Evidence, Question, relevant_chunks

SETS = ("synthetic", "revisions", "real", "real-2")  # files in --cases
DECIDE = {"code": check, "direct": judge_directly, "both": check_twice}
SHORT = {"meets": "pass", "does not meet": "fail", "insufficient evidence": "insufficient"}
SHORT["needs a person"] = "person"


def given(case: dict, chunks: list[dict], by_id: dict[str, Passage]) -> list[Passage]:
    """The first passage that holds each piece of evidence."""
    found: dict[str, Passage] = {}
    for e in case["evidence"]:
        one = Question(case["id"], "compliance", "", "", [Evidence(**e)])
        ids = relevant_chunks(one, chunks)
        if not ids:
            raise ValueError(f"{case['id']}: no passage holds {e['quote']!r}")
        first = next(iter(ids))
        found[first] = by_id[first]
    return list(found.values())


def report_passage(case: dict) -> list[Passage]:
    if "report" not in case:
        return []
    title = "Test report under review (synthetic, not a NASA document)"
    return [Passage(f"report/{case['id']}", "report", title, [], case["report"], 1, 1, "")]


def summary(rows: list[dict]) -> dict:
    def part(rows: list[dict]) -> dict:
        wanted = Counter(r["wanted"] for r in rows)
        fails = [r for r in rows if r["wanted"] == "fail"]
        missing = [r for r in rows if r["wanted"] == "insufficient"]
        return {
            "cases": len(rows),
            "right": sum(r["right"] for r in rows),
            "share_right": mean(r["right"] for r in rows),
            "wanted": dict(wanted),
            "to_a_person": sum(r["verdict"] == "person" for r in rows),
            "wrong": sum(not r["right"] and r["verdict"] != "person" for r in rows),
            "failures_passed": sum(r["verdict"] == "pass" for r in fails),
            "judged_without_evidence": sum(r["verdict"] in ("pass", "fail") for r in missing),
            "input_tokens_mean": mean(r["input_tokens"] for r in rows),
            "output_tokens_mean": mean(r["output_tokens"] for r in rows),
        }

    return {
        name: part(rows_of) | {"by_kind": kinds(rows_of)}
        for name in dict.fromkeys(r["set"] for r in rows)
        if (rows_of := [r for r in rows if r["set"] == name])
    }


def kinds(rows: list[dict]) -> dict:
    return {
        k: f"{sum(r['right'] for r in rows if r['kind'] == k)} of "
        f"{sum(r['kind'] == k for r in rows)}"
        for k in dict.fromkeys(r["kind"] for r in rows)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument("--cases", type=Path, default=Path("eval/compliance"))
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--passages", choices=("given", "search"), default="given")
    parser.add_argument("--ways", nargs="+", choices=DECIDE, default=["code", "direct"])
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--vectors", type=Path, help="folder written by neural.py, for search")
    parser.add_argument("--reranker", default="bge-reranker-v2-m3")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    passages = load(args.slice)
    by_id = {p.chunk_id: p for p in passages}
    chunks = [p.__dict__ for p in passages]
    register = Register.load(args.slice)
    store = StoredSearch(
        lambda: from_folder(passages, args.vectors, args.reranker),
        by_id,
        Store(args.out / "searches.jsonl"),
    )
    search = RevisionSearch(store, register).with_titles(passages)
    replies = Store(args.out / "replies.jsonl")
    llm = connect(args.model)

    cases = []
    for name in args.sets:
        lines = (args.cases / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        cases += [json.loads(line) for line in lines]
    rows: dict[str, list[dict]] = {way: [] for way in args.ways}
    for case in cases:
        if args.passages == "given":
            wanted = {e["doc_id"] for e in case["evidence"]}
            near = [c for c in chunks if c["doc_id"] in wanted]
            found = [search.label(p) for p in given(case, near, by_id)]
        else:
            found = search.search(case["question"], 8)
        shown = [*report_passage(case), *found]
        for way in args.ways:
            stored = StoredLLM(llm, replies, args.run)
            try:
                f = DECIDE[way](stored, case["question"], shown)
            except LLMError as e:
                print(f"{case['id']} {way}: {e}")
                verdict, reason, extraction, warnings = "error", str(e), None, []
            else:
                verdict, reason, warnings = SHORT[f.verdict], f.reason, f.warnings
                extraction = f.extraction.model_dump() if f.extraction else None
            rows[way].append(
                {
                    "id": case["id"],
                    "set": case["set"],
                    "kind": case["kind"],
                    "wanted": case["verdict"],
                    "verdict": verdict,
                    "right": verdict == case["verdict"],
                    "reason": reason,
                    "warnings": warnings,
                    "extraction": extraction,
                    "given": [p.chunk_id for p in shown],
                    "input_tokens": sum(r.input_tokens for r in stored.used),
                    "output_tokens": sum(r.output_tokens for r in stored.used),
                }
            )
        marks = "  ".join(f"{w} {rows[w][-1]['verdict']}" for w in args.ways)
        print(f"{case['id']} ({case['verdict']}): {marks}", flush=True)
    for way, done in rows.items():
        base = args.out / f"{args.passages}-{way}-{args.run}"
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done)
        base.with_suffix(".jsonl").write_text(lines, encoding="utf-8")
        s = summary(done)
        base.with_suffix(".summary.json").write_text(json.dumps(s, indent=1) + "\n")
        print(way, json.dumps({k: (v["right"], v["cases"], v["by_kind"]) for k, v in s.items()}))


if __name__ == "__main__":
    main()
