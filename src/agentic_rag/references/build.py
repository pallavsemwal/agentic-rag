"""rag-references: read the citations out of an ingested slice and write references.jsonl.

It needs only documents.jsonl and chunks.jsonl, so nothing has to be parsed again. One line is one
document citing another. A cited document that is in the collection is linked in one of four ways:

    standard number   NASA-STD-5001B, to that revision, or to the current one if none is named
    report number     NASA/TM-2013-217380, with the numbers from the yearly NTRS metadata; for AIAA
                      papers, words of the title must stand near it
    record number     20130009374
    title             the full title of at least five words with a year or a quotation mark near it,
                      unless the number of another document stands before it

Names of other documents (NPR 7120.5, MIL-STD-461) are kept without a link, so that one can ask who
cites them. A document's own number, as in its page headers, is not a citation.
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ..rag.passages import rows
from ..rag.revisions import Edition, Register, plain
from .names import Name, find, report_number

FILE = "references.jsonl"
PLACES = 5  # kept for each citation
AROUND = 160  # characters of context on each side
TITLE_WORDS, TITLE_LENGTH = 5, 30
WORD = re.compile(r"[a-z0-9]+")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
QUOTE = re.compile(r"[\"“”'‘]\s*$")
# What may stand between a document's number and its title: brackets, dates and section numbers, as in
# "JSC 20584 (2008) (Cited in 4.2.1.2) " and "JSC 62550, August 30, 2005 ".
BETWEEN = re.compile(
    r"(?:[\s\d.,:;~\"“–—-]|\([^)]*\)|References?|and|standard for|[A-Z](?=\W)|(?:Jan|Feb|Mar|Apr|May|Jun|"
    r"Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*)*",
    re.IGNORECASE,
)


def report_numbers(metadata: Path, ids: set[str]) -> dict[str, str]:
    """NASA report number to record, from the yearly metadata files."""
    found: dict[str, set[str]] = defaultdict(set)
    for path in sorted(metadata.glob("*.ndjson.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if (doc_id := str(record["id"])) in ids:
                    for text in record.get("otherReportNumbers") or []:
                        if number := report_number(text):
                            found[number].add(doc_id)
    return unique(found)


def unique(found: dict[str, set[str]]) -> dict[str, str]:
    """A number that several documents carry does not say which one is meant."""
    return {number: min(ids) for number, ids in found.items() if len(ids) == 1}


class Titles:
    """Looks for the titles of all documents in one pass over a text."""

    def __init__(self, titles: dict[str, str]):
        self.words: dict[str, list[str]] = {}
        self.starts: dict[tuple[str, ...], list[str]] = defaultdict(list)
        same = Counter(" ".join(WORD.findall(t.lower())) for t in titles.values())
        for doc_id, title in titles.items():
            words = WORD.findall(title.lower())
            text = " ".join(words)
            if len(words) >= TITLE_WORDS and len(text) >= TITLE_LENGTH and same[text] == 1:
                self.words[doc_id] = words
                self.starts[tuple(words[:TITLE_WORDS])].append(doc_id)

    def find(self, text: str) -> Iterator[tuple[str, int, int]]:
        """Document, start and end of each title in the text."""
        spans = [(m[0], m.start(), m.end()) for m in WORD.finditer(text.lower())]
        words = [w for w, _, _ in spans]
        for i in range(len(words) - TITLE_WORDS + 1):
            for doc_id in self.starts.get(tuple(words[i : i + TITLE_WORDS]), ()):
                title = self.words[doc_id]
                if words[i : i + len(title)] == title:
                    yield doc_id, spans[i][1], spans[i + len(title) - 1][2]


class Resolver:
    def __init__(self, documents: list[dict], register: Register, reports: dict[str, str]):
        self.register, self.reports = register, reports
        self.records = {}
        for d in documents:
            for record in [d["doc_id"], *d.get("record_ids", [])]:
                self.records[record] = d.get("duplicate_of") or d["doc_id"]

    def edition(self, family: str, letter: str) -> tuple[str, str]:
        """The cited edition of a standard and how it stands. "" if we do not hold the standard."""
        held = [e for e in self.register.families.get(family, []) if not e.draft]
        if not held:
            return "", ""
        current = self.register.current(family) or held[-1]
        if not letter:
            return current.doc_id, "no edition named"
        same = [e for e in held if e.letter == letter and not e.interim]
        if not same:
            return current.doc_id, "edition not held"
        # The last change of a revision replaces the ones before it.
        chosen: Edition = next((e for e in same if e.current), same[-1])
        return chosen.doc_id, "current" if chosen.current else "superseded"

    def resolve(self, name: Name, source: str = "") -> list[tuple[str, str]]:
        """Linked documents with their status. A standard cited without its volume means each one,
        except in one of its volumes, where it is the page header."""
        if name.kind == "NASA standard":
            family = plain(name.number.replace(" Volume ", "_VOL_"))
            volumes = [f for f in self.register.families if f.startswith(f"{family}v")]
            families = [family] if family in self.register.families else sorted(volumes)
            own = self.register.editions.get(source)
            if own and len(families) > 1 and plain(own.number) in families:
                return []
            found = [self.edition(f, name.edition) for f in families]
        elif name.kind == "NTRS record":
            found = [(name.number, "")]
        else:
            found = [(self.reports.get(name.number, ""), "")]
        return [(self.records[t], status) for t, status in found if t in self.records] or [("", "")]


def quote(text: str, start: int, end: int) -> str:
    left, right = max(0, start - AROUND), min(len(text), end + AROUND)
    piece = re.sub(r"\s+", " ", text[left:right]).strip()
    return f"{'…' if left else ''}{piece}{'…' if right < len(text) else ''}"


def names_in(text: str) -> list[Name]:
    return sorted(find(text), key=lambda n: n.start)


def same_paper(text: str, start: int, end: int, title: str) -> bool:
    """Whether at least half the longer words of a title stand around its number. AIAA numbers are
    often mistyped, in reference lists and in the metadata, so the number alone is not enough."""
    near = set(WORD.findall(text[max(0, start - 300) : end + 200].lower()))
    words = {w for w in WORD.findall(title.lower()) if len(w) > 3}
    return bool(words) and len(words & near) >= len(words) / 2


def cited(text: str, start: int, end: int, names: list[Name]) -> bool:
    """Whether a title stands in a citation of that document, not in a list of abbreviations or
    behind the number of another document with the same title."""
    if any(
        n.start < start and BETWEEN.fullmatch(text, n.start + len(n.text), start) for n in names
    ):
        return False
    near = YEAR.search(text[end : end + 200])
    return bool(near or QUOTE.search(text[:start]))


def extract(
    documents: list[dict],
    chunks: Iterable[dict],
    register: Register,
    reports: dict[str, str],
    each: Callable = map,
) -> list[dict]:
    """One row for each document and what it cites. `each` can be the map of a process pool."""
    by_id = {d["doc_id"]: d for d in documents}
    kept = {k: d["title"] for k, d in by_id.items() if not d.get("duplicate_of")}
    superseded = register.superseded
    titles = Titles({k: t for k, t in kept.items() if k not in superseded})
    resolver = Resolver(documents, register, reports)
    own_titles = {k: " ".join(WORD.findall(t.lower())) for k, t in kept.items()}

    def family(doc_id: str) -> str:
        edition = register.editions.get(doc_id)
        return plain(edition.number) if edition else doc_id

    own_numbers = defaultdict(set)
    for number, doc_id in reports.items():
        own_numbers[doc_id].add(number)
    edges: dict[tuple[str, str, str], dict] = {}

    def add(chunk: dict, name: Name, target: str, status: str, end: int) -> None:
        source = chunk["doc_id"]
        if target and family(target) == family(source):
            return
        key = (source, target or name.number, name.edition)
        edge = edges.setdefault(
            key,
            {
                "source": source,
                "target": target,
                "kind": name.kind,
                "number": name.number,
                "edition": name.edition,
                "status": status,
                "count": 0,
                "places": [],
            },
        )
        if edge["kind"] == "title" and name.kind != "title":  # a number says more than a title
            edge |= {"kind": name.kind, "number": name.number, "status": status}
        edge["count"] += 1
        if len(edge["places"]) < PLACES:
            edge["places"].append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["first_page"],
                    "quote": quote(chunk["text"], name.start, end),
                }
            )

    # A figure's chunk repeats paragraphs that are in the text as well.
    chunks = [c for c in chunks if c["kind"] != "figure"]
    for chunk, names in zip(chunks, each(names_in, [c["text"] for c in chunks]), strict=True):
        text, source = chunk["text"], chunk["doc_id"]
        named: set[tuple[str, str]] = set()  # one passage counts once for each document
        families: set[str] = set()
        for name in names:
            if name.number in own_numbers[source] or name.number == source:
                continue
            for target, status in resolver.resolve(name, source):
                end = name.start + len(name.text)
                paper = name.kind == "AIAA paper" and target
                if paper and not same_paper(text, name.start, end, by_id[target]["title"]):
                    target = ""
                families.add(family(target))
                if (target or name.number, name.edition) not in named:
                    named.add((target or name.number, name.edition))
                    add(chunk, name, target, status, end)
        for doc_id, start, end in titles.find(text):
            title = " ".join(titles.words[doc_id])
            if family(doc_id) in families or title in own_titles.get(source, ""):
                continue
            if not cited(text, start, end, names):
                continue
            families.add(family(doc_id))
            status = "no edition named" if doc_id in register.editions else ""
            name = Name("title", by_id[doc_id]["title"], "", text[start:end], start)
            add(chunk, name, doc_id, status, end)
    return list(edges.values())


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-references", description=__doc__.splitlines()[0])
    parser.add_argument("--slice", type=Path, default=Path("data/ingest/slice-1000"))
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata"))
    args = parser.parse_args()
    documents = list(rows(args.slice / "documents.jsonl"))
    reports = report_numbers(args.metadata, {d["doc_id"] for d in documents})
    if not reports:
        print(f"No report numbers in {args.metadata}. Run `rag-corpus metadata` to link reports.")
    chunks = rows(args.slice / "chunks.jsonl")
    with ProcessPoolExecutor() as pool:
        each = partial(pool.map, chunksize=500)
        edges = extract(documents, chunks, Register.load(args.slice), reports, each)
    with (args.slice / FILE).open("w", encoding="utf-8") as f:
        for edge in edges:
            f.write(json.dumps(edge, ensure_ascii=False) + "\n")
    linked = [e for e in edges if e["target"]]
    missing = Counter(e["number"] for e in edges if not e["target"] and e["kind"][:4] == "NASA")
    print(
        json.dumps(
            {
                "citations": len(edges),
                "linked": len(linked),
                "linked_by": Counter(e["kind"] for e in linked),
                "citing_documents": len({e["source"] for e in edges}),
                "documents_with_links": len({e["source"] for e in linked}),
                "status": Counter(e["status"] for e in linked if e["status"]),
                "report_numbers": len(reports),
                "most_cited_nasa_documents_not_held": dict(missing.most_common(15)),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
