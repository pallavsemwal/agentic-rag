"""Write summaries of several documents in two ways: rag-summaries --model <provider:model> --out ...

    notes   the model takes notes from one document at a time, then joins them
    single  the model gets the same passages in one prompt

Both are checked by the same rules, so the difference is the way of writing.
"""

import argparse
import json
from pathlib import Path

from ..llm import connect
from ..rag.hybrid import SavedSearch
from ..rag.passages import load
from ..rag.summary import RULES, Cited, Summariser, Summary, numbered

SINGLE = f"""\
You write a summary on a topic from passages of several NASA documents.

{RULES.format(source="passages")}
- Write 3 to 6 points. Where documents agree, join them in one point and cite all of them.
- Where documents differ, say so in one point that names both."""


class SinglePrompt(Summariser):
    def summarise(self, topic: str) -> Summary:
        passages = [p for group in self.groups(topic) for p in group]
        summary = Summary(topic, [], passages=passages)
        user = f"Topic: {topic}\n\nPassages:\n\n{numbered(passages)}"
        for text, cited in self._points(summary, SINGLE, user, passages):
            self.add(summary, Cited(text, cited))
        return summary


def row(way: str, model: str, s: Summary) -> dict:
    documents = {p.doc_id for p in s.passages}
    used = {p.doc_id for point in s.points for p in point.passages}
    return {
        "way": way,
        "model": model,
        "topic": s.topic,
        "documents_given": len(documents),
        "documents_cited": len(used),
        "points_from_several": sum(len({p.doc_id for p in c.passages}) > 1 for c in s.points),
        "points": [{"text": c.text, "cited": [p.chunk_id for p in c.passages]} for c in s.points],
        "dropped": s.dropped,
        "given": [p.chunk_id for p in s.passages],
        "calls": s.calls,
        "llm_seconds": round(s.llm_seconds, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument("--ranking", type=Path, default=Path("eval/summary-topics.json"))
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    search, llm = SavedSearch(load(args.slice), args.ranking), connect(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for topic in search.ranked:
            for way, kind in (("notes", Summariser), ("single", SinglePrompt)):
                r = row(way, args.model, kind(search, llm).summarise(topic))
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                print(
                    f"{way:6} {topic}: {len(r['points'])} points, {len(r['dropped'])} dropped, "
                    f"{r['documents_cited']}/{r['documents_given']} documents cited",
                    flush=True,
                )


if __name__ == "__main__":
    main()
