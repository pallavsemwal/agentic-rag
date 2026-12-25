"""Run the answer checks over saved answers: rag-checks <run.jsonl> ... --with code,minicheck

Writes one row per given answer to <out>/<run>.<check>.jsonl. A stopped run continues.
"""

import argparse
import json
import time
from pathlib import Path

from ..llm import LLMError, QuotaExhausted, connect
from ..rag.checks import missing_items, unsupported_numbers
from ..rag.passages import load
from ..rag.review import review


def code(question, answer, cited, given) -> dict:
    return {
        "numbers": unsupported_numbers(answer, question, cited),
        "items": missing_items(question, given),
    }


def minicheck():
    from ..rag.verify import ClaimChecker

    checker = ClaimChecker()
    return lambda question, answer, cited, given: {"claims": checker.score(answer, cited)}


def lettucedetect():
    from ..rag.verify import SpanChecker

    checker = SpanChecker()

    def check(question, answer, cited, given):
        tokens = checker.tokens(question, given, answer)
        return {"tokens": [(start, end, round(s, 4)) for start, end, s in tokens]}

    return check


def reviewer(model: str):
    llm = connect(model)

    def check(question, answer, cited, given):
        reply = review(llm, question, answer, given)
        return reply.output.model_dump() | {
            "model": reply.model,
            "llm_seconds": round(reply.seconds, 3),  # without the pause that keeps to a quota
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
        }

    return check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument(
        "--with",
        dest="check",
        required=True,
        help="code, minicheck, lettucedetect, or provider:model for a review by an LLM",
    )
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--out", type=Path, default=Path("data/runs/checks"))
    args = parser.parse_args()
    passages = {p.chunk_id: p for p in load(args.slice)}
    builders = {"code": lambda: code, "minicheck": minicheck, "lettucedetect": lettucedetect}
    check = builders.get(args.check, lambda: reviewer(args.check))()
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.check.replace(":", "-").replace("/", "-")
    for run in args.runs:
        out = args.out / f"{run.stem}.{name}.jsonl"
        old = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
        kept = {r["id"]: r for r in map(json.loads, old) if "error" not in r}
        rows = [json.loads(line) for line in run.read_text(encoding="utf-8").splitlines()]
        with out.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept.values())
            for row in rows:
                if not row.get("answered") or row["id"] in kept:
                    continue
                cited, given = ([passages[i] for i in row[k]] for k in ("cited", "given"))
                started = time.perf_counter()
                try:
                    result = check(row["question"], row["answer"], cited, given)
                except QuotaExhausted as e:
                    raise SystemExit(f"Stopped; run again to continue. {e}") from e
                except LLMError as e:
                    result = {"error": str(e)}
                result = {"id": row["id"], "correct": row["correct"]} | result
                result["seconds"] = round(time.perf_counter() - started, 3)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
        print(f"{out}: done", flush=True)


if __name__ == "__main__":
    main()
