"""Which revision of a standard a PDF holds, read from its title page, and how they chain."""

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass, field

DATE = re.compile(
    r"(?:approved|approval date):?\s*(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",
    re.IGNORECASE,
)
CHANGE = re.compile(r"w/?\s*change\s*(\d+)|\bchange\s*(\d+)\b", re.IGNORECASE)
SUPERSEDES = re.compile(
    r"supersed(?:ing|es):?\s+((?:NASA|MSFC|NHB|JSC|KSC|SSP|GSFC)[^.]{3,120})", re.IGNORECASE
)


@dataclass
class Revision:
    doc_id: str
    number: str
    letter: str = ""  # "" is the baseline
    change: int = 0
    interim: bool = False
    draft: bool = False
    approved: str = ""
    current: bool = False
    supersedes: str = ""  # doc_id
    superseded_by: str = ""  # doc_id
    stated: str = ""  # what the title page says it replaces
    same_as: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        name = f"Revision {self.letter}" if self.letter else "Baseline"
        name += f" with Change {self.change}" if self.change else ""
        name = f"Interim {name}" if self.interim else name
        return f"{name} (draft)" if self.draft else name

    def order(self) -> tuple:
        # Interim and draft versions come before the approved one they lead to.
        return (self.letter, not self.interim, self.change, not self.draft)


def _iso(text: str) -> str:
    if re.match(r"\d{4}-", text):
        year, month, day = text.split("-")
    else:
        month, day, year = re.split(r"[-/]", text)
        year = year if len(year) == 4 else f"{'19' if int(year) > 50 else '20'}{year}"
    if int(month) > 12:  # one title page prints 2025-15-07
        month, day = day, month
    return f"{year}-{int(month):02d}-{int(day):02d}"


def read_revision(doc_id: str, number: str, title_page: str, file_name: str = "") -> Revision:
    page = re.sub(r"\s+", " ", title_page.replace("–", "-").replace("—", "-"))
    head = re.split(r"supersed(?:ing|es)", page, flags=re.IGNORECASE)[0]
    base = re.sub(r"_VOL_?\d+$", "", number, flags=re.IGNORECASE)
    kind, _, digits = base.rpartition("-")
    digits = re.sub(r"(?<=\d)[A-Z]$", "", digits)  # one record is numbered "4001A"
    # The number as printed, allowing "NASA STD-2821", "NASA-STD-(I)-6016" and a volume.
    pattern = re.compile(
        rf"{re.escape(kind).replace(chr(92) + '-', '[- ]?')}-?\s?(?P<interim>\(I\)-?)?-?\s?"
        rf"{re.escape(digits)}(?P<letter>[A-Z])?\b"
        rf"(?:,?\s*vol(?:ume|\.)?\s*\d+)?(?:,?\s*rev(?:ision|\.)?\s*(?P<rev>[A-Z])\b)?"
        rf"(?:,?\s*V(?P<version>\d)\.\d)?",
        re.IGNORECASE,
    )
    letter, interim = "", bool(re.search(r"\binterim\b", head, re.IGNORECASE))
    for match in pattern.finditer(head):
        letter = (match["letter"] or match["rev"] or "").upper()
        interim = interim or bool(match["interim"])
        if match["version"] and int(match["version"]) > 1:
            letter = chr(ord("A") + int(match["version"]) - 2)
        if letter:
            break
    if not letter and (
        m := re.search(rf"{re.escape(digits)}([a-z])(?![a-z])", file_name, re.IGNORECASE)
    ):
        letter = m[1].upper()
    change = CHANGE.search(head)
    stated = SUPERSEDES.search(page)
    approved = DATE.search(page)
    return Revision(
        doc_id,
        number,
        letter,
        int(change[1] or change[2]) if change else 0,
        interim,
        bool(re.search(r"official draft|\bredlined?\b", f"{page} {file_name}", re.IGNORECASE)),
        _iso(approved[1]) if approved else "",
        stated=stated[1].strip() if stated else "",
    )


def link_revisions(
    revisions: list[Revision], listed_current: set[str] = frozenset()
) -> list[Revision]:
    """Order each standard's revisions, mark one as current, and join each to its neighbours."""
    families: dict[str, list[Revision]] = defaultdict(list)
    for revision in revisions:
        families[revision.number].append(revision)
    for family in families.values():
        distinct: dict[tuple, Revision] = {}
        # Prefer the file that the standards site lists as current when two are the same.
        for revision in sorted(family, key=lambda r: r.doc_id not in listed_current):
            key = revision.order()
            if key in distinct:
                distinct[key].same_as.append(revision.doc_id)
                revision.same_as = [distinct[key].doc_id]
            else:
                distinct[key] = revision
        chain = [distinct[k] for k in sorted(distinct) if not distinct[k].draft]
        for older, newer in itertools.pairwise(chain):
            older.superseded_by, newer.supersedes = newer.doc_id, older.doc_id
        listed = [r for r in chain if r.doc_id in listed_current]
        if listed:
            listed[-1].current = True
    return revisions
