"""Score saved answers again after a change to the questions: rag-rescore <run.jsonl> ...

The model is not called. Each run's summary is rewritten beside it.
"""

import argparse
import json
from pathlib import Path

from ..rag.answer import Answer
from ..rag.passages import load
from .answers import score, summarise
from .questions import load as load_questions


def rescore(row: dict, question, passages: dict) -> dict:
    if "error" in row:
        return row
    answer = Answer(
        question=question.question,
        text=row["answer"],
        answered=row["answered"],
        verdict=row["verdict"],
        citations=[passages[i] for i in row["cited"]],
        invalid_citations=row["invalid_citations"],
        passages=[passages[i] for i in row["given"]],
        model=row["model"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        search_seconds=row["search_seconds"],
        llm_seconds=row["llm_seconds"],
    )
    return score(question, answer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions-60.jsonl"))
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    args = parser.parse_args()
    questions = {q.id: q for q in load_questions(args.questions)}
    passages = {p.chunk_id: p for p in load(args.slice)}
    for path in args.runs:
        before = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        # An answer to an earlier wording of a question says nothing about the new one.
        same = [r for r in before if r.get("question") == questions[r["id"]].question]
        if len(same) < len(before):
            print(f"{path.stem}: {len(before) - len(same)} answers to reworded questions left out")
        before = same
        after = [rescore(r, questions[r["id"]], passages) for r in before]
        for old, new in zip(before, after, strict=True):
            if old.get("correct") != new.get("correct"):
                print(f"{path.stem} {old['id']}: {old.get('correct')} -> {new.get('correct')}")
        lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in after)
        path.write_text("".join(lines), encoding="utf-8")
        summary_path = path.with_suffix(".summary.json")
        summary = json.loads(summary_path.read_text()) | summarise(after)
        summary_path.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"{path.stem}: correct {summary['correct_answerable']}")


if __name__ == "__main__":
    main()
