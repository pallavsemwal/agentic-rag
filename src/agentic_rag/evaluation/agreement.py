"""Do the automatic scores agree with a person? rag-agreement --runs <run.jsonl> ...

Labels say whether the cited passages support an answer and whether it answers the question.
An answer is right by the person if it answers the question fully: "Yes", not "Partly".

--second adds marks of a second round, made with the reference answer in view. They replace the first
label of the same answer in the part "combined". `marked_by` in that file says who made them.

Cohen's kappa is the agreement beyond what the two would reach by chance: 0 is chance, 1 is full.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .coverage import interval, read


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    agree = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if chance == 1 else float((agree - chance) / (1 - chance))


def compare(name: str, judge: np.ndarray, person: np.ndarray, groups: np.ndarray) -> dict:
    """Both are True where the answer is called right."""
    low, high = interval(lambda i: kappa(judge[i], person[i]), groups)
    return {
        "judge": name,
        "answers": len(person),
        "agree": int((judge == person).sum()),
        "kappa": round(kappa(judge, person), 3),
        "kappa_interval": [round(low, 3), round(high, 3)],
        "both_wrong": int((~judge & ~person).sum()),
        "only_judge_says_wrong": int((~judge & person).sum()),
        "only_person_says_wrong": int((judge & ~person).sum()),
    }


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, default=Path("eval/labels/labels.jsonl"))
    parser.add_argument("--second", type=Path, help="marks of a second round")
    parser.add_argument("--key", type=Path, default=Path("eval/labels/key.jsonl"))
    parser.add_argument("--checks", type=Path, default=Path("data/runs/checks"))
    parser.add_argument("--review", default="gemini-gemini-3.5-flash-lite")
    parser.add_argument("--show", action="store_true", help="print the answers they disagree on")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    labels = {r["label"]: r for r in lines(args.labels)}
    runs = {p.stem: read(p) for p in args.runs}
    rows = []
    for k in lines(args.key):
        review = read(args.checks / f"{k['run']}.{args.review}.jsonl")[k["id"]]
        rows.append(labels[k["label"]] | k | {"review": review, "row": runs[k["run"]][k["id"]]})
    results = []
    for part in ("all", "not discussed"):
        chosen = [r for r in rows if part == "all" or not r["discussed"]]
        groups = np.array([r["id"] for r in chosen])
        person = np.array([r["answers"] == "Yes" for r in chosen])
        judges = {
            "rules": np.array([r["row"]["correct"] for r in chosen]),
            "review": np.array([r["review"]["problem"] == "none" for r in chosen]),
        }
        for name, judge in judges.items():
            results.append({"labels": part} | compare(name, judge, person, groups))
            print(json.dumps(results[-1]))
        results.append(
            {"labels": part}
            | compare("rules against review", judges["review"], judges["rules"], groups)
        )
        print(json.dumps(results[-1]))
    if args.second:
        second = {r["label"]: r["right"] == "Yes" for r in lines(args.second)}
        for part in ("second round", "combined"):
            chosen = [r for r in rows if part == "combined" or r["label"] in second]
            marks = np.array([second.get(r["label"], r["answers"] == "Yes") for r in chosen])
            judges = {
                "rules": [r["row"]["correct"] for r in chosen],
                "review": [r["review"]["problem"] == "none" for r in chosen],
            }
            if part == "second round":
                judges["first round"] = [r["answers"] == "Yes" for r in chosen]
            groups = np.array([r["id"] for r in chosen])
            for name, judge in judges.items():
                results.append({"labels": part} | compare(name, np.array(judge), marks, groups))
                print(json.dumps(results[-1]))
    if args.show:
        for r in rows:
            verdicts = (
                r["answers"] == "Yes",
                r["row"]["correct"],
                r["review"]["problem"] == "none",
            )
            if len(set(verdicts)) > 1:
                print(
                    f"\n{r['label']} {r['run']} {r['id']}  person {r['supported']}/{r['answers']}"
                    f"  rules {verdicts[1]}  review {r['review']['problem']}  {r['at']}"
                    f"\n Q {r['row']['question']}\n REF {r['row']['reference']}"
                    f"\n A {r['row']['answer']}"
                )
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
