"""Measure each part of the agent alone: rag-agent --model <provider:model> --vectors ... --out ...

    fixed   one search, one answer (step 5), with the checks of step 6
    wide    fixed, with 14 passages instead of 8: is it only more text that helps?
    split   the model splits the question into searches first
    retry   an answer with a problem leads to a new search, at most twice
    both    split and retry
    chosen  split and at most one retry, the setting that is kept

Step 8 adds the revision-aware search (rag/revisions.py) to two of them:

    labels          chosen, and headings say whether a revision is current
    versions        labels, superseded revisions left out unless asked for, and revision history
    fixed-versions  the same search without the agent

Changes that are tested on top of one of these are added with "+", such as versions+complete:

    technical  one more search in technical words, if the question uses everyday ones
    complete   the answer prompt asks for every condition and exception
    checklist  the review goes through the facts one by one

Replies and searches are stored and shared by all arms. So the arms differ only where the agent
does something different, not by chance, and a stopped run continues where it was. The stored
reply keeps its tokens and seconds, so every arm still pays for all of its own calls.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from ..agent import Agent
from ..llm import LLM, QuotaExhausted, Reply, connect
from ..rag.answer import Answer, Search
from ..rag.hybrid import from_folder
from ..rag.passages import Passage, load
from ..rag.revisions import Register, RevisionSearch
from .answers import mean, score
from .questions import TYPES, Question
from .questions import load as load_questions

ARMS = {
    "fixed": {"plan": False, "retries": 0},
    "wide": {"plan": False, "retries": 0, "k": 14},
    "split": {"plan": True, "retries": 0},
    "retry": {"plan": False, "retries": 2},
    "both": {"plan": True, "retries": 2},
    "chosen": {"plan": True, "retries": 1},
}
VERSION_ARMS = {
    "labels": ("chosen", {"leave_out": False, "history": False}),
    "versions": ("chosen", {}),
    "fixed-versions": ("fixed", {}),
}
CHANGES = ("technical", "complete", "checklist")
DEPTH = 20  # results stored per query


def arm_name(name: str) -> str:
    """Accepts a known arm with any changes after it."""
    base, *changes = name.split("+")
    if base not in ARMS | VERSION_ARMS or set(changes) - set(CHANGES):
        raise argparse.ArgumentTypeError(f"unknown arm {name}")
    return name


class Stopped(RuntimeError):
    """Not an LLMError, so that the agent does not treat a used-up quota as a failed step."""


class Store:
    """One JSON object per line, each with a key. Appended at once, so nothing paid for is lost."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        self.rows = {r["key"]: r["value"] for r in map(json.loads, lines)}
        self.path = path

    def add(self, key: str, value) -> None:
        self.rows[key] = value
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


@dataclass
class StoredLLM:
    llm: LLM
    store: Store
    run: int = 1  # another run asks everything again
    used: list[Reply] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.llm.name

    def generate(self, system, user, schema):
        text = "\n\0".join([self.name, str(self.run), schema.__name__, system, user])
        key = hashlib.sha256(text.encode()).hexdigest()
        if key not in self.store.rows:
            try:
                reply = self.llm.generate(system, user, schema)
            except QuotaExhausted as e:
                raise Stopped(str(e)) from e
            row = reply.__dict__ | {"output": reply.output.model_dump()}
            self.store.add(key, row)
        row = self.store.rows[key]
        reply = Reply(**row | {"output": schema.model_validate(row["output"])})
        self.used.append(reply)
        return reply


@dataclass
class StoredSearch:
    build: object  # makes the search, only when a query is not stored
    passages: dict[str, Passage]
    store: Store
    live: Search | None = None
    queries: int = 0
    name: str = "stored"

    def search(self, query: str, k: int, without: frozenset[str] = frozenset()) -> list[Passage]:
        self.queries += 1
        key = query
        if without:
            left_out = hashlib.sha256("\n".join(sorted(without)).encode()).hexdigest()[:12]
            key = f"{query}\n\0{left_out}"
        if key not in self.store.rows:
            self.live = self.live or self.build()
            found = self.live.search(query, DEPTH, without)
            self.store.add(key, [p.chunk_id for p in found])
        return [self.passages[i] for i in self.store.rows[key][:k]]


def wrong_version(question: Question, answer: Answer, register: Register) -> bool:
    """The answer cites an edition that the question does not ask for."""
    out_of_scope = frozenset.intersection(*register.scopes(question.question))
    return any(p.doc_id in out_of_scope for p in answer.citations)


def result(question, outcome, llm: StoredLLM, search: StoredSearch, register: Register) -> dict:
    row = score(question, outcome.answer)
    if question.type == "unanswerable":
        success = not outcome.shown
    else:
        # Declining is right for the compliance questions whose answer is "insufficient".
        success = row["correct"] and (outcome.shown or not outcome.answer.answered)
    return row | {
        "problems": outcome.problems,
        "shown": outcome.shown,
        "success": success,
        "wrong_shown": outcome.shown and not row["correct"],
        "wrong_version": outcome.shown and wrong_version(question, outcome.answer, register),
        "retries": outcome.retries,
        "searches": search.queries,
        "calls": len(llm.used),
        "all_input_tokens": sum(r.input_tokens for r in llm.used),
        "all_output_tokens": sum(r.output_tokens for r in llm.used),
        "all_llm_seconds": round(sum(r.seconds for r in llm.used), 3),
        "steps": outcome.steps,
    }


def summary(rows: list[dict]) -> dict:
    known = [r for r in rows if r["type"] != "unanswerable"]
    fields = ("searches", "calls", "all_input_tokens", "all_output_tokens", "all_llm_seconds")
    return {
        "questions": len(rows),
        "correct_answerable": mean(r["correct"] for r in known),
        "evidence_found": mean(r["evidence_found"] for r in known),
        "success": mean(r["success"] for r in rows),
        "wrong_shown": sum(r["wrong_shown"] for r in rows),
        "wrong_version": sum(r["wrong_version"] for r in rows),
        "shown": sum(r["shown"] for r in rows),
        "retried": sum(r["retries"] > 0 for r in rows),
        **{f"{f}_mean": mean(r[f] for r in rows) for f in fields},
        "success_by_type": {t: mean(r["success"] for r in rows if r["type"] == t) for t in TYPES},
        "correct_by_type": {t: mean(r["correct"] for r in rows if r["type"] == t) for t in TYPES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument("--reviewer", help="provider:model, by default the same as --model")
    parser.add_argument("--arms", nargs="+", type=arm_name, default=list(ARMS))
    parser.add_argument("--run", type=int, default=1, help="another number asks everything again")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions-60.jsonl"))
    parser.add_argument("--only", help="only question IDs that start with this")
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--vectors", type=Path, required=True, help="folder written by neural.py")
    parser.add_argument("--reranker", default="bge-reranker-v2-m3")
    parser.add_argument("--ranking", type=Path, help="rankings to start the search store from")
    parser.add_argument("--replies", type=Path, help="reply store to share with another index")
    parser.add_argument("--out", type=Path, required=True, help="folder for results and stores")
    args = parser.parse_args()

    passages = load(args.slice)
    searches = Store(args.out / "searches.jsonl")
    if args.ranking:
        ranked = json.loads(args.ranking.read_text(encoding="utf-8"))["ranked"]
        searches.rows = {q: ids[:DEPTH] for q, ids in ranked.items()} | searches.rows
    replies = Store(args.replies or args.out / "replies.jsonl")
    writer, reviewer = connect(args.model), connect(args.reviewer or args.model)
    by_id = {p.chunk_id: p for p in passages}
    search = StoredSearch(
        lambda: from_folder(passages, args.vectors, args.reranker), by_id, searches
    )
    register = Register.load(args.slice)
    searches_by_arm = {
        arm: RevisionSearch(search, register, **switches).with_titles(passages)
        for arm, (_, switches) in VERSION_ARMS.items()
    }
    questions = [
        q for q in load_questions(args.questions) if not args.only or q.id.startswith(args.only)
    ]
    rows: dict[str, list[dict]] = {arm: [] for arm in args.arms}
    try:
        for q in questions:
            for arm in args.arms:
                llm = StoredLLM(writer, replies, args.run)
                review = StoredLLM(reviewer, replies, args.run, llm.used)
                search.queries = 0
                base, *changes = arm.split("+")
                settings = ARMS[VERSION_ARMS[base][0] if base in VERSION_ARMS else base]
                settings = settings | dict.fromkeys(changes, True)
                agent = Agent(searches_by_arm.get(base, search), llm, review, **settings)
                rows[arm].append(result(q, agent.ask(q.question), llm, search, register))
            marks = "  ".join(
                f"{a} {'ok' if rows[a][-1]['success'] else 'no'}/{rows[a][-1]['retries']}"
                for a in args.arms
            )
            print(f"{q.id}: {marks}", flush=True)
    except Stopped as e:
        raise SystemExit(f"Stopped; run the same command again to continue. {e}") from e
    for arm, done in rows.items():
        base = args.out / f"{arm}-{args.run}"
        lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done)
        base.with_suffix(".jsonl").write_text(lines, encoding="utf-8")
        s = {"arm": arm, "model": args.model, "run": args.run} | summary(done)
        base.with_suffix(".summary.json").write_text(json.dumps(s, indent=1) + "\n")
        print(json.dumps({k: v for k, v in s.items() if not k.endswith("by_type")}))


if __name__ == "__main__":
    main()
