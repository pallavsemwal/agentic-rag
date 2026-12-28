import json

import pytest

from agentic_rag.rag.revisions import Register
from agentic_rag.references.build import extract
from agentic_rag.references.links import Links
from agentic_rag.references.names import find, report_number


def names(text):
    return {(n.number, n.edition) for n in find(text)}


@pytest.mark.parametrize(
    "text, number, edition",
    [
        ("per NASA-STD-5001B, Structural", "NASA-STD-5001", "B"),
        ("NASA STD 5001 Revision B", "NASA-STD-5001", "B"),
        ("in NASA Standard 2821.", "NASA-STD-2821", ""),
        ("NASA-STD-(I)-6016", "NASA-STD-6016", ""),
        ("NASA-STD-3001, Volume 1, Rev. C", "NASA-STD-3001 Volume 1", "C"),
        ("NASA-HDBK-8739.19-3", "NASA-HDBK-8739.19-3", ""),
        ("NPR 7120.5F", "NPR 7120.5", "F"),
        ("MIL STD-461F", "MIL-STD-461", "F"),
        ("ASTM E1820-18", "ASTM E1820", "18"),
        ("ISO 2631-1:1997", "ISO 2631-1", "1997"),
        ("ANSI/AIAA S-080-1998", "AIAA S-080", "1998"),
        ("AIAA Paper 96-0143", "AIAA-1996-143", ""),
        ("NASA/TM—2011–216467", "TM-2011-216467", ""),
    ],
)
def test_a_name_has_one_spelling_and_its_edition_apart(text, number, edition):
    assert names(text) == {(number, edition)}


def test_report_numbers_keep_series_and_volume():
    assert report_number("NASA TM X-73537") == "TM-X-73537"
    assert report_number("NASA/TM-2000-209891/VOL191") == "TM-2000-209891-V191"
    assert report_number("Rept-11669") == ""


def standard(doc_id, number, revision, current, title="A Standard"):
    s = {"number": number, "revision": revision, "approved": "", "current": current, "draft": False}
    return {"doc_id": doc_id, "title": title, "url": f"https://x.test/{doc_id}", "standard": s}


def report(doc_id, title):
    return {"doc_id": doc_id, "title": title, "url": f"https://x.test/{doc_id}"}


PAPER = "Fatigue of Thin Aluminum Panels under Load"
DOCUMENTS = [
    standard("S1__0", "NASA-STD-5001", "Revision B", True),
    standard("S1__1", "NASA-STD-5001", "Revision A", False),
    standard("S2__0", "NASA-STD-3001_VOL_1", "Baseline", True),
    standard("S3__0", "NASA-STD-3001_VOL_2", "Baseline", True),
    report("R1", "Test of a Bracket"),
    report("R2", PAPER),
    report("R3", "Another Report"),
]


@pytest.fixture
def links(tmp_path):
    def build(*texts):
        rows = "".join(json.dumps(d) + "\n" for d in DOCUMENTS)
        (tmp_path / "documents.jsonl").write_text(rows)
        register = Register.load(tmp_path)
        chunks = [
            {"chunk_id": f"{d}/c{i}", "doc_id": d, "kind": "text", "text": t, "first_page": i}
            for i, (d, t) in enumerate(texts, 1)
        ]
        edges = extract(DOCUMENTS, chunks, register, {"TM-2001-1234": "R3", "AIAA-2001-77": "R2"})
        return Links(DOCUMENTS, edges, register)

    return build


def test_a_standard_links_to_the_cited_edition_and_says_how_it_stands(links):
    found = links(("R1", "See NASA-STD-5001A."), ("R3", "See NASA-STD-5001, and NASA-STD-5001C."))
    [old] = found.cites("R1")
    assert (old.doc_id, old.cited_as, old.status) == ("S1__1", "NASA-STD-5001A", "superseded")
    assert {(c.doc_id, c.status) for c in found.cites("R3")} == {
        ("S1__0", "no edition named"),
        ("S1__0", "edition not held"),
    }
    # All editions are one standard for the question of who cites it.
    assert {c.doc_id for c in found.cited_by("S1__0")} == {"R1", "R3"}


def test_own_numbers_are_not_citations(links):
    found = links(
        ("S1__0", "NASA-STD-5001B page 3"), ("S2__0", "NASA-STD-3001"), ("R3", "NASA/TM-2001-1234")
    )
    assert not any(found.cites(d) for d in ("S1__0", "S2__0", "R3"))


def test_a_standard_without_its_volume_links_to_each(links):
    assert {c.doc_id for c in links(("R1", "NASA-STD-3001")).cites("R1")} == {"S2__0", "S3__0"}


def test_reports_link_by_number_and_by_title(links):
    found = links(("R1", f'Ref. 1: "{PAPER}," 2001. Ref. 2: NASA/TM--2001-1234.'))
    assert {(c.doc_id, c.places[0].page) for c in found.cites("R1")} == {("R2", 1), ("R3", 1)}


@pytest.mark.parametrize(
    "text",
    [
        f"FTP {PAPER} FTS flight test",  # a list of abbreviations
        f"JSC 20584 (2008) (Cited in section 4.2) {PAPER}, 2008",  # another document, same title
    ],
)
def test_a_title_outside_a_citation_is_not_linked(links, text):
    assert not [c for c in links(("R1", text)).cites("R1") if c.doc_id]


def test_who_cites_a_document_outside_the_collection(links):
    found = links(("R1", "per MIL-STD-461F"), ("R3", "per MIL-STD-461E"), ("S1__1", "MIL-STD-461"))
    assert {c.doc_id for c in found.citing("mil-std-461")} == {"R1", "R3"}  # S1__1 is superseded
    assert {c.doc_id for c in found.citing("MIL-STD-461F")} == {"R1"}
    assert len(found.citing("MIL-STD-461", superseded=True)) == 3


def test_an_aiaa_number_needs_words_of_the_title(links):
    right = links(("R1", "Roe, Thin Aluminum Panels in Fatigue, AIAA Paper 2001-0077"))
    wrong = links(("R1", "Roe, Formation Flight Benefits, AIAA Paper 2001-0077"))
    assert [c.doc_id for c in right.cites("R1")] == ["R2"]
    assert [c.doc_id for c in wrong.cites("R1")] == [""]
