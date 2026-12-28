"""Look up what a document cites and what cites it, from the file that rag-references writes."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..rag.passages import document_name, rows
from ..rag.revisions import Register, plain
from .build import FILE
from .names import find


@dataclass
class Place:
    chunk_id: str
    page: int
    quote: str
    url: str


@dataclass
class Link:
    doc_id: str  # the document at the other end, "" if it is not in the collection
    name: str
    cited_as: str  # the number with its edition, or the title
    status: str  # of the cited edition: current, superseded, edition not held, no edition named
    count: int  # passages that cite it
    places: list[Place]


class Links:
    def __init__(self, documents: list[dict], edges: list[dict], register: Register):
        self.documents = {d["doc_id"]: d for d in documents}
        self.register = register
        self.out: dict[str, list[dict]] = defaultdict(list)
        self.into: dict[str, list[dict]] = defaultdict(list)
        self.by_number: dict[str, list[dict]] = defaultdict(list)
        for edge in edges:
            self.out[edge["source"]].append(edge)
            self.by_number[edge["number"].lower()].append(edge)
            if edge["target"]:
                self.into[self.family(edge["target"])].append(edge)

    @classmethod
    def load(cls, slice_dir: Path) -> "Links":
        """Raises FileNotFoundError if rag-references has not been run for this slice."""
        documents, register = list(rows(slice_dir / "documents.jsonl")), Register.load(slice_dir)
        return cls(documents, list(rows(slice_dir / FILE)), register)

    def family(self, doc_id: str) -> str:
        """All editions of a standard are one family."""
        edition = self.register.editions.get(doc_id)
        return plain(edition.number) if edition else doc_id

    def name(self, doc_id: str) -> str:
        return document_name(self.documents[doc_id])

    def link(self, edge: dict, other: str) -> Link:
        url = self.documents[edge["source"]]["url"]
        letter = edge["edition"]
        apart = " Revision " if "Volume" in edge["number"] else ""
        separator = "-" if letter[:1].isdigit() else apart
        cited_as = edge["number"] + (f"{separator}{letter}" if letter else "")
        return Link(
            other,
            self.name(other) if other else cited_as,
            cited_as,
            edge["status"],
            edge["count"],
            [Place(p["chunk_id"], p["page"], p["quote"], url) for p in edge["places"]],
        )

    def cites(self, doc_id: str) -> list[Link]:
        """What a document cites: documents of the collection first, then the most cited."""
        edges = sorted(self.out[doc_id], key=lambda e: (not e["target"], -e["count"], e["number"]))
        return [self.link(e, e["target"]) for e in edges]

    def cited_by(self, doc_id: str, superseded: bool = False) -> list[Link]:
        """What cites a document, in any edition. Citing standards that are superseded are left out,
        because their current edition has its own citations."""
        return self._citing(self.into[self.family(doc_id)], superseded)

    def citing(self, number: str, superseded: bool = False) -> list[Link]:
        """What cites a document that need not be in the collection, such as MIL-STD-461."""
        named = next(iter(find(number)), None)
        edges = self.by_number[(named.number if named else number).lower()]
        if named and named.edition:
            edges = [e for e in edges if e["edition"] == named.edition]
        return self._citing(edges, superseded)

    def _citing(self, edges: list[dict], superseded: bool) -> list[Link]:
        kept = [e for e in edges if superseded or e["source"] not in self.register.superseded]
        return [self.link(e, e["source"]) for e in sorted(kept, key=lambda e: -e["count"])]
