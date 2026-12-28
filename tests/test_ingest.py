from agentic_rag.ingest.chunk import chunk_document, estimate_tokens, sections
from agentic_rag.ingest.duplicates import find_duplicates
from agentic_rag.ingest.figures import attach_mentions, mentioned_numbers
from agentic_rag.ingest.layout import STAMP, Line, build_blocks, drop_running_lines, join_lines
from agentic_rag.ingest.model import Block, ParsedDocument
from agentic_rag.ingest.pdfium import is_garbled
from agentic_rag.ingest.revisions import link_revisions, read_revision

PROSE = "The structure shall be tested to the factors in this section before it is accepted for use"


def page(*rows, number=1, top=700):
    """Rows are text, or (text, bold); "" leaves a blank line."""
    lines, y = [], top
    for row in rows:
        text, bold = row if isinstance(row, tuple) else (row, False)
        if text:
            lines.append(Line(text, number, 72, 72 + 5 * len(text), y, y + 11, 12, bold))
        y -= 14
    return lines


def kinds(blocks):
    return [(b.kind, b.text) for b in blocks if b.kind != "text"]


def test_headings_take_their_depth_from_the_number():
    blocks = build_blocks(
        page(
            ("4. REQUIREMENTS", True),
            "",
            PROSE,
            PROSE,
            "",
            ("4.2.1 Metallic Structures", True),
            "",
            PROSE,
            PROSE,
        )
    )
    found = [(b.level, b.text) for b in blocks if b.kind == "heading"]
    assert found == [(1, "4. REQUIREMENTS"), (3, "4.2.1 Metallic Structures")]


def test_numbered_list_items_and_sentences_are_not_headings():
    blocks = build_blocks(page(PROSE, PROSE, "1. Remove the cover plate", "2. Fit the seal", PROSE))
    assert kinds(blocks) == []


def test_table_keeps_rows_and_bold_column_titles():
    blocks = build_blocks(
        page(
            PROSE,
            PROSE,
            "",
            ("Table 1—Minimum Design Factors", True),
            "",
            ("Proof Test Factor", True),
            "Prototype 1.4 1.0",
            "Protoflight 1.4 1.25",
            "",
            PROSE,
            PROSE,
        )
    )
    assert kinds(blocks) == [
        ("caption", "Table 1—Minimum Design Factors"),
        ("table", "Proof Test Factor\nPrototype 1.4 1.0\nProtoflight 1.4 1.25"),
    ]
    assert blocks[-1].text.startswith(PROSE)


def test_a_sentence_about_a_figure_is_not_a_caption():
    blocks = build_blocks(page(PROSE, "Figure 3 shows the test setup, which was used", PROSE))
    assert kinds(blocks) == []


def test_contents_pages_are_dropped():
    entries = [f"{i}. Section title ........ {i}" for i in range(1, 6)]
    blocks = build_blocks(page("Contents", *entries) + page(PROSE, PROSE, number=2))
    assert [b.page for b in blocks] == [2]


def test_running_headers_go_but_the_title_page_keeps_its_number():
    lines = []
    for number in range(1, 7):
        lines += page("NASA-STD-5001B", "", *[PROSE] * 40, number=number, top=760)
    kept = drop_running_lines(lines, dict.fromkeys(range(1, 7), 792.0), 6)
    assert [line.page for line in kept if line.text == "NASA-STD-5001B"] == [1]


def test_split_words_follow_the_documents_own_spelling():
    from collections import Counter

    words = Counter({"non-crystalline": 2, "requirement": 5})
    assert join_lines(["a non-", "crystalline solid"], words) == "a non-crystalline solid"
    assert join_lines(["the require-", "ment is"], words) == "the requirement is"


def make(*blocks):
    return ParsedDocument("doc", "test", 9, [Block(*b) for b in blocks])


def test_chunks_respect_sections_size_and_repeat_the_table_caption():
    long = " ".join(f"Sentence number {i} is about loads." for i in range(200))
    rows = "\n".join(f"row {i} 1.4 1.25" for i in range(400))
    doc = make(
        ("heading", "1 Scope", 1, 1),
        ("text", long, 1),
        ("heading", "2 Loads", 2, 1),
        ("caption", "Table 1. Loads", 2),
        ("table", rows, 2),
    )
    chunks = chunk_document(doc, target=400, table_limit=600)
    text = [c for c in chunks if c.kind == "text"]
    tables = [c for c in chunks if c.kind == "table"]
    assert all(c.tokens <= 400 and c.path == ["1 Scope"] for c in text)
    assert " ".join(c.text.replace("\n", " ") for c in text) == long
    assert len(tables) > 1 and all(c.text.startswith("Table 1. Loads\n") for c in tables)
    assert "\n".join(c.text.split("\n", 1)[1] for c in tables) == rows
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_small_neighbours_merge_only_under_the_same_parent():
    doc = make(
        ("heading", "4 Tests", 1, 1),
        ("heading", "4.1 Shock", 1, 2),
        ("text", "Shock is 40 g.", 1),
        ("heading", "4.2 Heat", 2, 2),
        ("text", "Heat is 90 C.", 2),
        ("heading", "5 Records", 3, 1),
        ("text", "Keep records.", 3),
    )
    first, second = chunk_document(doc)
    assert first.path == ["4 Tests"] and (first.first_page, first.last_page) == (1, 2)
    assert first.text == "4.1 Shock\nShock is 40 g.\n4.2 Heat\nHeat is 90 C."
    assert second.path == ["5 Records"]
    assert [s.path[-1] for s in sections(doc)] == ["4.1 Shock", "4.2 Heat", "5 Records"]


def test_a_chunk_that_starts_inside_a_list_repeats_what_introduces_it():
    items = [("text", f"{letter}. {PROSE}.", 1) for letter in "abcdefghijklmnopqrstuvwxyz"]
    doc = make(
        ("heading", "4 Tests", 1, 1),
        ("text", "Low voltage practices", 1),
        ("text", "Do the following:", 1),
        *items,
    )
    plain, repeated = (chunk_document(doc, target=200, repeat_heading=r) for r in (False, True))
    assert [c.chunk_id for c in plain] == [c.chunk_id for c in repeated] and len(plain) > 2
    assert plain[0].text == repeated[0].text
    for before, after in zip(plain[1:], repeated[1:], strict=True):
        assert after.text == f"Low voltage practices\nDo the following:\n{before.text}"


def test_figures_carry_the_paragraphs_that_mention_them():
    assert mentioned_numbers("see Figs. 3 and 4, and Figures 6 through 8") == {
        "3",
        "4",
        "6",
        "7",
        "8",
    }
    doc = attach_mentions(
        make(
            ("text", "The rig is new. Figure 2 shows the rig. It weighs 40 kg.", 1),
            ("caption", "Figure 2. Test rig", 2),
            ("text", "Figure 12 is unrelated.", 3),
        )
    )
    assert len(doc.figures) == 1 and len(doc.figures[0].mentions) == 1
    chunk = next(c for c in chunk_document(doc) if c.kind == "figure")
    assert chunk.text == "Figure 2. Test rig\nFigure 2 shows the rig. It weighs 40 kg."


def test_duplicates_need_the_same_numbers_as_well_as_the_same_words():
    base = " ".join(f"word{chr(97 + i % 26)}{chr(97 + i // 26)} text" for i in range(300))
    texts = {
        "a": f"{base} dose 100 krad result 4.84 volts",
        "b": f"{base} dose 100 krad result 4.84 volts end",
        "c": f"{base} dose 300 krad result 2.10 volts",
        "d": "something else entirely " * 60,
    }
    assert find_duplicates(texts) == [["a", "b"]]
    assert find_duplicates(texts, lambda a, b: False) == []


def test_revisions_are_read_and_chained():
    pages = {
        "b3": "NASA TECHNICAL STANDARD NASA-STD-5001B w/CHANGE 3: REVALIDATION Approved: 2014-08-06 "
        "Superseding NASA-STD-5001B w/Change 2",
        "base": "NASA-STD-5001 JUNE 21, 1996",
        "a": "NASA-STD-5001A Approved: 08-05-2008 Superseding NASA-STD-5001 and NASA-STD-(I)-5001A",
        "b": "NASA-STD-5001B Approved: 08-06-2014 Superseding NASA-STD-5001A",
        "draft": "NASA-STD-5001C This official draft has not been approved",
        "interim": "INTERIM NASA TECHNICAL STANDARD NASA-STD-(I)-5001A Approved: 09-12-2006",
    }
    found = [read_revision(k, "NASA-STD-5001", v) for k, v in pages.items()]
    by_id = {r.doc_id: r for r in link_revisions(found, {"b3"})}
    assert by_id["b3"].label == "Revision B with Change 3" and by_id["b3"].current
    assert by_id["a"].approved == "2008-08-05"
    chain, at = [], "base"
    while at:
        chain.append(at)
        at = by_id[at].superseded_by
    assert chain == ["base", "interim", "a", "b", "b3"]
    assert by_id["draft"].draft and not by_id["draft"].current


def test_revision_formats_found_in_the_corpus():
    volume = read_revision("v", "NASA-STD-3001_VOL_2", "NASA-STD-3001, Volume 2, Revision F")
    assert volume.letter == "F"
    assert read_revision("x", "NASA-STD-2821", "NASA STD-2821 V2.0").letter == "A"
    assert read_revision("y", "NASA-HDBK-4001A", "NASA-HDBK-4001A").letter == "A"


def test_token_estimate_counts_digits_separately():
    assert estimate_tokens("load 1.25") == 5


def test_pages_with_unmapped_fonts_are_recognised():
    assert is_garbled([5, 8, 22, 3] * 30)
    assert not is_garbled([ord(c) for c in PROSE * 2])


def test_headings_without_text_are_not_lost():
    doc = make(
        ("heading", "NASA-STD-1", 1, 1),
        ("heading", "Approved: 2020-01-01", 1, 1),
        ("heading", "1 Scope", 2, 1),
        ("text", "This applies to all.", 2),
    )
    (chunk,) = chunk_document(doc)
    assert chunk.text == "NASA-STD-1\nApproved: 2020-01-01\nThis applies to all."
    assert (chunk.first_page, chunk.path) == (1, ["1 Scope"])


def test_reseller_stamps_are_removed():
    stamp = (
        "Copyright NASA Provided by Accuris Licensee=NASA/1, User=Someone, A No reproduction or "
        "networking permitted without license from Accuris Not for Resale, 09/27/2024 13:45:26 MDT "
        "--`,`,```,,```,,,```,``````,`,`,-``,,`,,,,-``,,`,,,,---4.4.2.29 The provider shall act"
    )
    assert " ".join(STAMP.sub(" ", stamp).split()) == "4.4.2.29 The provider shall act"
