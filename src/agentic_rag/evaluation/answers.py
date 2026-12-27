"""Score answers on the question set, by rules rather than by another model.

For each question that has an answer in the corpus:

    evidence found    share of its evidence that is in the passages given to the model
    evidence cited    share of its evidence that is in the passages the answer cites
    facts right       every key fact (value, name) of the reference answer is in the answer
    correct           answered, facts right, and for compliance the verdict matches

For a question with no answer in the corpus, correct means the model declined.

The facts check cannot see a wrong statement standing beside the right value, so it is an upper
bound. Read the answers too: they are written next to the scores.
"""

import argparse
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..llm import LLMError, QuotaExhausted, connect
from ..rag.answer import Answer, Answerer
from ..rag.hybrid import SavedSearch
from ..rag.passages import KeywordSearch, Passage, load
from .questions import TYPES, Question, relevant_chunks
from .questions import load as load_questions

DASHES = re.compile(r"[\u2010-\u2015\u2212]")


def tidy(text: str) -> str:
    return re.sub(r"\s+", " ", DASHES.sub("-", text)).lower()


def has_fact(text: str, wordings: list[str]) -> bool:
    """True if any wording is there. "1.4" is not found inside "1.45", "11.4" or "1.4.2"."""
    text = tidy(text)
    return any(re.search(rf"(?<![\w.]){re.escape(w)}(?!\d|\.\d)", text) for w in wordings)


def evidence_share(question: Question, passages: list[Passage]) -> float:
    chunks = [asdict(p) for p in passages]
    found = 0
    for e in question.evidence:
        one = Question(question.id, question.type, "", "", [e])
        found += bool(relevant_chunks(one, chunks))
    return found / len(question.evidence)


def score(question: Question, answer: Answer) -> dict:
    row = {
        "id": question.id,
        "type": question.type,
        "question": question.question,
        "reference": question.answer,
        "answer": answer.text,
        "answered": answer.answered,
        "verdict": answer.verdict,
        "cited": [p.chunk_id for p in answer.citations],
        "invalid_citations": answer.invalid_citations,
        "given": [p.chunk_id for p in answer.passages],
        "model": answer.model,
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "search_seconds": round(answer.search_seconds, 4),
        "llm_seconds": round(answer.llm_seconds, 2),
    }
    if question.type == "unanswerable":
        return row | {"correct": not answer.answered}
    facts = all(has_fact(answer.text, wordings) for wordings in question.facts)
    facts = facts and not any(phrase in tidy(answer.text) for phrase in question.reject)
    says_it = any(phrase in tidy(answer.text) for phrase in question.verdict_phrases)
    verdict = question.type != "compliance" or answer.verdict == question.verdict or says_it
    # "Insufficient" is itself an answer, whichever way the model sets the flag.
    answered = answer.answered or (question.verdict == "insufficient" == answer.verdict)
    return row | {
        "evidence_found": evidence_share(question, answer.passages),
        "evidence_cited": evidence_share(question, answer.citations),
        "facts_right": facts,
        "verdict_right": verdict,
        "correct": answered and facts and verdict,
    }


def mean(values) -> float | None:
    values = list(values)
    return round(float(np.mean(values)), 4) if values else None


def summarise(rows: list[dict]) -> dict:
    scored = [r for r in rows if "error" not in r]
    known = [r for r in scored if r["type"] != "unanswerable"]
    unknown = [r for r in scored if r["type"] == "unanswerable"]
    full = [r for r in known if r["evidence_found"] == 1]
    none = [r for r in known if r["evidence_found"] == 0]
    result = {
        "questions": len(rows),
        "errors": len(rows) - len(scored),
        "correct_answerable": mean(r["correct"] for r in known),
        "evidence_found": mean(r["evidence_found"] for r in known),
        "evidence_cited": mean(r["evidence_cited"] for r in known),
        "correct_with_all_evidence": mean(r["correct"] for r in full),
        "questions_with_all_evidence": len(full),
        "answered_without_evidence": mean(r["answered"] for r in none),
        "questions_without_evidence": len(none),
        "declined_unanswerable": mean(not r["answered"] for r in unknown),
        "verdict_right": mean(r["verdict_right"] for r in known if r["type"] == "compliance"),
        "answers_without_citation": sum(r["answered"] and not r["cited"] for r in scored),
        "input_tokens_mean": mean(r["input_tokens"] for r in scored),
        "output_tokens_mean": mean(r["output_tokens"] for r in scored),
    }
    if scored:
        times = [r["search_seconds"] + r["llm_seconds"] for r in scored]
        result["seconds_p50"], result["seconds_p95"] = (
            round(float(x), 2) for x in np.percentile(times, [50, 95])
        )
    result["by_type"] = {
        t: {
            "correct": mean(r["correct"] for r in scored if r["type"] == t),
            "evidence_found": mean(r["evidence_found"] for r in known if r["type"] == t),
        }
        for t in TYPES
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions-60.jsonl"))
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--k", type=int, default=8, help="passages given to the model")
    parser.add_argument("--ranking", type=Path, help="use rankings from rag-experiments --save")
    parser.add_argument("--only", help="only question IDs that start with this")
    parser.add_argument(
        "--perfect-search",
        action="store_true",
        help="give the model exactly the passages that hold the evidence, to test it alone",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="keep the answers in --out and ask only the rest"
    )
    args = parser.parse_args()

    questions = [
        q for q in load_questions(args.questions) if not args.only or q.id.startswith(args.only)
    ]
    passages = load(args.slice)
    if args.ranking:
        search = SavedSearch(passages, args.ranking)
    else:
        search = KeywordSearch(passages[:1] if args.perfect_search else passages)
    answerer = Answerer(search, connect(args.model), args.k)
    by_document = defaultdict(list)
    for p in passages:
        by_document[p.doc_id].append(p)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, done = [], {}
    if args.resume and args.out.exists():
        kept = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
        done = {r["id"]: r for r in kept if "error" not in r}
    stopped = None
    with args.out.open("w", encoding="utf-8") as f:
        # Written back first, so that killing this run cannot lose an answer already paid for.
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values())
        f.flush()
        for q in questions:
            if q.id in done:
                rows.append(done[q.id])
                continue
            started = time.perf_counter()
            try:
                if args.perfect_search:
                    if not q.evidence:
                        continue
                    near = [p for e in q.evidence for p in by_document[e.doc_id]]
                    ids = relevant_chunks(q, (asdict(p) for p in near))
                    given = list({p.chunk_id: p for p in near if p.chunk_id in ids}.values())
                    answer = answerer.ask_over(q.question, given)
                else:
                    answer = answerer.ask(q.question)
                rows.append(score(q, answer))
            except QuotaExhausted as e:
                stopped = e
                break
            except LLMError as e:
                rows.append({"id": q.id, "type": q.type, "error": str(e)})
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            f.flush()
            state = rows[-1].get("correct", "error")
            print(f"{q.id}: {state} ({time.perf_counter() - started:.0f} s)", flush=True)
    if stopped:
        kept = len({r["id"] for r in rows} | set(done))
        raise SystemExit(f"{kept} answers kept; run again with --resume. {stopped}")
    if done:  # back into question order
        lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        args.out.write_text("".join(lines), encoding="utf-8")
    summary = summarise(rows)
    params = {
        "model": args.model,
        "search": "perfect" if args.perfect_search else answerer.search.name,
        "k": args.k,
        "passages": len(passages),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(params | summary, indent=1) + "\n")
    print(json.dumps(params | summary, indent=1))
    if not args.only:
        from .cli import log

        flat = {k: v for k, v in summary.items() if isinstance(v, int | float)}
        for kind, values in summary["by_type"].items():
            flat |= {f"{kind}_{k}": v for k, v in values.items() if v is not None}
        log("questions-60", params, flat)


if __name__ == "__main__":
    main()
