"""Search that knows which revision of a standard is meant.

A standard is held in every revision, and the wording barely differs between them. Search alone
cannot tell them apart, so the title-page metadata does it by rule:

    the question names a revision    only that revision of that standard is searched
    it names several                 each one is searched, so that all sides are shown
    it asks about the history        nothing is left out
    it names none                    superseded revisions are left out

Every passage of a standard then says in its heading whether it is current. If the question asks
which revision is current, the revision history is added to the title page of that standard.
"""

import itertools
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .passages import Passage, rows

NUMBER = re.compile(
    r"\bNASA[- ](?P<kind>STD|HDBK)[- ](?P<interim>\(I\)-?)?(?P<digits>\d{4,}(?:\.\d+)?(?:-\d+)?)"
    r"(?P<letter>[A-Z])?(?![A-Za-z\d])(?:,?\s*vol(?:ume|\.)?\s*(?P<volume>\d))?",
    re.IGNORECASE,
)
LETTER = re.compile(r"\b[Rr][Ee][Vv](?:ision|s?\.)?\s+([A-Z])\b")
CHANGE = re.compile(r"\bchange\s+(\d)\b", re.IGNORECASE)
YEAR = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")
BASELINE = re.compile(
    r"\b(baseline|original|first (?:approved|version|issue|release)\w*)\b", re.IGNORECASE
)
INTERIM = re.compile(r"\binterim\b", re.IGNORECASE)
NOW = re.compile(r"\b(current(?:ly)?|latest|newest|now|today|still|in force)\b", re.IGNORECASE)
HISTORY = re.compile(
    r"\b(previous|earlier|older|superseded?|history|used to|what (?:has )?changed|revisions)\b"
    r"|\bchanged? (?:since|from|between|over)\b|\bhow (?:has|have|did)\b.*\bchanged?\b",
    re.IGNORECASE,
)
ASKS_REVISION = re.compile(
    r"\b(?:current|latest|newest|which|what)\s+(?:revision|version|issue)\b"
    r"|\bstill\b.*\bcurrent\b|\bin force\b|\bsuperseded\b|\brevision is it\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Edition:
    """One revision of one standard, as its title page states it."""

    doc_id: str
    number: str  # as in the metadata, for example NASA-STD-3001_VOL_2
    label: str
    approved: str
    current: bool
    draft: bool

    @property
    def letter(self) -> str:
        found = re.search(r"Revision ([A-Z])", self.label)
        return found[1] if found else ""

    @property
    def change(self) -> str:
        found = re.search(r"Change (\d+)", self.label)
        return found[1] if found else ""

    @property
    def interim(self) -> bool:
        return self.label.startswith("Interim")


def plain(number: str) -> str:
    """NASA-STD-3001_VOL_2 and NASA-STD-8719.14 as "std3001v2" and "std871914"."""
    number = re.sub(r"[-_ ]VOL(?:UME)?[-_ ]?(\d)", r"v\1", number, flags=re.IGNORECASE)
    number = re.sub(r"(?<=\d)[A-Z]$", "", number)
    return re.sub(r"[^a-z0-9]", "", number.lower().removeprefix("nasa"))


class Register:
    """The editions of every standard, oldest first."""

    def __init__(self, editions: list[Edition]):
        self.editions = {e.doc_id: e for e in editions}
        self.families: dict[str, list[Edition]] = defaultdict(list)
        for e in sorted(editions, key=lambda e: (e.letter, not e.interim, e.change, not e.draft)):
            self.families[plain(e.number)].append(e)
        self.superseded = frozenset(
            e.doc_id
            for family in self.families.values()
            if any(e.current for e in family)
            for e in family
            if not e.current
        )

    @classmethod
    def load(cls, slice_dir: Path) -> "Register":
        found = []
        for d in rows(slice_dir / "documents.jsonl"):
            if s := d.get("standard"):
                approved = s["approved"]
                found.append(
                    Edition(
                        d["doc_id"], s["number"], s["revision"], approved, s["current"], s["draft"]
                    )
                )
        return cls(found)

    def current(self, family: str) -> Edition | None:
        return next((e for e in self.families[family] if e.current), None)

    def mentioned(self, text: str) -> list[tuple[str, re.Match]]:
        """Standards of the corpus that a text names. A volume that is left out matches each."""
        found = []
        for m in NUMBER.finditer(text):
            name = f"{m['kind']}{m['digits']}".lower().replace(".", "").replace("-", "")
            name += f"v{m['volume']}" if m["volume"] else ""
            found += [(f, m) for f in self.families if f == name or f.startswith(f"{name}v")]
        return found

    def named(self, query: str) -> dict[str, list[Edition]]:
        """The editions that a query names, by standard. Empty if it names a standard only."""
        found: dict[str, list[Edition]] = {}
        mentioned = self.mentioned(query)
        attached: dict[str, set[str]] = defaultdict(set)
        for family, m in mentioned:
            if m["letter"]:
                attached[family].add(m["letter"].upper())
        loose = set(LETTER.findall(query))
        changes, years = set(CHANGE.findall(query)), set(YEAR.findall(query))
        for family in dict.fromkeys(f for f, _ in mentioned):
            editions = [e for e in self.families[family] if not e.draft]
            letters = attached[family] | loose
            interim = bool(INTERIM.search(query)) or any(
                m["interim"] for f, m in mentioned if f == family
            )
            baseline = bool(BASELINE.search(query))
            chosen = []
            for e in editions:
                if e.letter and e.letter in letters and not e.interim:
                    # "Revision B" without a change is every change of Revision B.
                    chosen.append(e)
                elif not e.letter and (interim if e.interim else baseline):
                    chosen.append(e)
            if changes and (exact := [e for e in chosen if e.change in changes]):
                chosen = exact
            if not chosen and years:
                chosen = [e for e in editions if e.approved[:4] in years]
            if chosen and NOW.search(query):
                chosen += [e for e in editions if e.current and e not in chosen]
            if chosen:
                found[family] = one_each(chosen)
        return found

    def scopes(self, query: str) -> list[frozenset[str]]:
        """Documents to leave out, one set for each search that the query needs."""
        named = self.named(query)
        if not named:
            return [frozenset() if HISTORY.search(query) else self.superseded]
        keep_apart = max(named.values(), key=len)
        scopes = []
        for edition in keep_apart:
            kept = {edition.doc_id}
            family = {e.doc_id for e in self.families[plain(edition.number)]}
            for editions in named.values():
                if editions is not keep_apart:
                    kept |= {e.doc_id for e in editions}
                    family |= {e.doc_id for e in self.families[plain(editions[0].number)]}
            scopes.append(frozenset((self.superseded | family) - kept))
        return scopes

    def status(self, doc_id: str) -> str:
        edition = self.editions.get(doc_id)
        if not edition:
            return ""
        if edition.current:
            return "current"
        now = self.current(plain(edition.number))
        kind = "draft" if edition.draft else "superseded"
        return f"{kind}, the current one is {now.label}" if now else ""

    def history(self, family: str) -> str:
        lines = [
            f"- {e.label}: approved {e.approved or 'date not stated'}"
            + (", CURRENT" if e.current else ", superseded")
            for e in self.families[family]
            if not e.draft
        ]
        name = self.families[family][0].number.replace("_VOL_", " Volume ")
        return (
            f"Revision history of {name}, from the title pages in this collection:\n"
            + "\n".join(lines)
        )


def one_each(editions: list[Edition]) -> list[Edition]:
    """One edition per revision. "Revision B" means B with its last change, which replaces the file
    before it. "Baseline" or "original" means the first one."""
    kept: dict[tuple[str, bool], Edition] = {}
    for e in editions:
        if e.letter or e.current:
            kept[(e.letter, e.interim)] = e
        else:
            kept.setdefault((e.letter, e.interim), e)
    return list(kept.values())


class RevisionSearch:
    """Wraps a search. `leave_out` and `history` can be switched off to measure each part."""

    def __init__(self, search, register: Register, leave_out: bool = True, history: bool = True):
        self.inner, self.register = search, register
        self.leave_out, self.history = leave_out, history
        self.name = f"{search.name}, revision-aware"
        self.titles: dict[str, Passage] = {}

    def with_titles(self, passages: list[Passage]) -> "RevisionSearch":
        """The first passage of each edition, for the revision history."""
        for p in passages:
            if p.doc_id in self.register.editions:
                self.titles.setdefault(p.doc_id, p)
        return self

    def label(self, passage: Passage) -> Passage:
        status = self.register.status(passage.doc_id)
        return replace(passage, document=f"{passage.document} [{status}]") if status else passage

    def search(self, query: str, k: int) -> list[Passage]:
        if self.leave_out:
            rankings = [self.inner.search(query, k, s) for s in self.register.scopes(query)]
        else:
            rankings = [self.inner.search(query, k)]
        chosen: dict[str, Passage] = {}
        for tier in itertools.zip_longest(*rankings):
            for p in tier:
                if p and len(chosen) < k:
                    chosen.setdefault(p.chunk_id, p)
        found = [self.label(p) for p in chosen.values()]
        return self.add_history(query, found, k) if self.history else found

    def add_history(self, query: str, found: list[Passage], k: int) -> list[Passage]:
        if not ASKS_REVISION.search(query):
            return found
        families = list(dict.fromkeys(f for f, _ in self.register.mentioned(query)))
        if not families:  # "the standard that governs X": the passages say which one that is
            counts = Counter(
                f for p in found for f in {f for f, _ in self.register.mentioned(p.text)}
            )
            families = [f for f, _ in counts.most_common(2)]
        pages = []
        for family in families[:2]:
            now = self.register.current(family)
            if now and (title := self.titles.get(now.doc_id)):
                text = f"{self.register.history(family)}\n\nTitle page:\n{title.text}"
                pages.append(replace(self.label(title), text=text))
        ids = {p.chunk_id for p in pages}
        others = [p for p in found if p.chunk_id not in ids]
        return [*others[: k - len(pages)], *pages]
