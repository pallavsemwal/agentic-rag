"""Split a parsed document into chunks that follow its sections.

- A chunk never crosses into an unrelated section. Tiny neighbours with the same parent merge.
- Tables stay whole up to a hard limit, then split between rows with the caption repeated.
- Each chunk names its section, so the full section can be handed to the LLM later.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

from .model import Block, ParsedDocument

PIECE = re.compile(r"[A-Za-z]+|\d|[^\w\s]|\w")
LIST_ITEM = re.compile(
    r"(?:[a-zA-Z]|\d{1,2}|[ivx]{1,4})[.)]\s|\((?:[a-zA-Z]|\d{1,2}|[ivx]{1,4})\)\s|[•▪–]\s"
)
SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[A-Z0-9])")


def estimate_tokens(text: str) -> int:
    """Close to an LLM tokenizer without loading one: digits and symbols cost one each."""
    return sum(1 + (len(p) - 1) // 8 for p in PIECE.findall(text))


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section_id: str
    path: list[str]  # headings from the top down
    kind: str  # text | table | figure
    text: str
    first_page: int
    last_page: int
    tokens: int

    def to_dict(self) -> dict:
        return asdict(self)

    def search_text(self, title: str) -> str:
        """What gets indexed: a chunk alone often doesn't say what document or part it is in."""
        return "\n".join([" > ".join([title, *self.path]), self.text])


@dataclass
class Section:
    index: int
    path: list[str]
    blocks: list[Block]


def sections(doc: ParsedDocument) -> list[Section]:
    out = [Section(0, [], [])]
    stack: list[tuple[int, Block, bool]] = []  # level, heading, whether any text sits under it
    orphans: list[Block] = []
    for block in doc.blocks:
        if block.kind == "heading":
            while stack and stack[-1][0] >= block.level:
                _, heading, used = stack.pop()
                if not used:
                    orphans.append(heading)
            stack.append((block.level, block, False))
            out.append(Section(len(out), [heading.text for _, heading, _ in stack], []))
            continue
        # A heading with nothing under it is often the title page: the document's number,
        # revision and date. It leads the next text instead of getting lost.
        out[-1].blocks.extend(Block("text", h.text, h.page) for h in orphans)
        orphans = []
        out[-1].blocks.append(block)
        stack = [(level, heading, True) for level, heading, _ in stack]
    out[-1].blocks.extend(Block("text", h.text, h.page) for h in orphans)
    if stack and not stack[-1][2]:
        out[-1].blocks.append(Block("text", stack[-1][1].text, stack[-1][1].page))
    return [s for s in out if s.blocks]


def _split_text(text: str, limit: int, count: Callable[[str], int]) -> Iterator[str]:
    """Split at sentences; a single over-long sentence is split at words."""
    parts: list[str] = []
    for sentence in SENTENCE.split(text):
        if count(sentence) <= limit:
            parts.append(sentence)
            continue
        words, piece = sentence.split(), []
        size = 0
        for word in words:
            cost = count(word)
            if piece and size + cost > limit:
                parts.append(" ".join(piece))
                piece, size = [], 0
            piece.append(word)
            size += cost
        parts.append(" ".join(piece))
    yield from _pack(parts, limit, count, " ")


def _title_like(text: str) -> bool:
    return len(text.split()) <= 12 and text[-1:] not in ".;:,?!"


def list_heading(before: str, text: str, limit: int, count: Callable[[str], int]) -> str:
    """What introduces a list: the line that ends in a colon, with its title if it has one."""
    if not text.endswith(":"):
        return text if _title_like(text) else ""
    introduction = text if count(text) <= limit else SENTENCE.split(text)[-1]
    if count(introduction) > limit:
        return ""
    return f"{before}\n{introduction}" if before and _title_like(before) else introduction


def _pack(parts: list[str], limit: int, count: Callable[[str], int], glue: str) -> Iterator[str]:
    held: list[str] = []
    size = 0
    for part in parts:
        cost = count(part)
        if held and size + cost > limit:
            yield glue.join(held)
            held, size = [], 0
        held.append(part)
        size += cost
    if held:
        yield glue.join(held)


def chunk_document(
    doc: ParsedDocument,
    target: int = 400,
    minimum: int = 80,
    table_limit: int = 1200,
    count: Callable[[str], int] = estimate_tokens,
    repeat_heading: bool = False,
) -> list[Chunk]:
    """`repeat_heading`: a chunk that starts inside a list begins with the line that introduces
    the list. It does not count towards `target`, so chunks keep their borders and their IDs."""
    chunks: list[Chunk] = []

    def add(section: str, path: list[str], kind: str, text: str, pages: tuple[int, int]) -> None:
        number = f"{doc.doc_id}/c{len(chunks):04d}"
        chunks.append(Chunk(number, doc.doc_id, section, path, kind, text, *pages, count(text)))

    held: list[tuple[str, int]] = []  # text and page
    held_path: list[str] = []
    held_section = ""
    size = 0
    lead = ""  # what introduces the list that we are in

    def flush() -> None:
        nonlocal held, size
        if held:
            pages = (min(p for _, p in held), max(p for _, p in held))
            add(held_section, held_path, "text", "\n".join(t for t, _ in held), pages)
        held, size = [], 0

    for section in sections(doc):
        name = f"{doc.doc_id}/s{section.index:04d}"
        siblings = held_path[:-1] == section.path[:-1] and len(section.path) > 1
        if held and size < minimum and siblings and held_path:
            # Both headings go into the text, because the path now stops at their parent.
            if held_path != section.path[:-1]:
                held.insert(0, (held_path[-1], held[0][1]))
            held.append((section.path[-1], section.blocks[0].page))
            held_path = section.path[:-1]
            size += count(section.path[-1])
        else:
            flush()
            held_path, held_section = section.path, name
        caption, before, lead = "", "", ""
        for block in section.blocks:
            if block.kind == "caption":
                is_table = block.text.lower().startswith("table")
                caption = block.text if is_table else ""  # figures get their own chunks below
                continue
            if block.kind == "table":
                body = block.text.split("\n")
                room = max(target // 2, table_limit - count(caption))
                for piece in _pack(body, room, count, "\n"):
                    text = f"{caption}\n{piece}" if caption else piece
                    add(name, section.path, "table", text, (block.page, block.page))
                caption = ""
                continue
            if caption:  # the caption's table was not recognised, so keep the words
                held.append((caption, block.page))
                size += count(caption)
                caption = ""
            for piece in _split_text(block.text, target, count):
                cost = count(piece)
                if held and size + cost > target:
                    flush()
                    held_path, held_section = section.path, name
                    if repeat_heading and lead and LIST_ITEM.match(piece):
                        held.append((lead, block.page))
                held.append((piece, block.page))
                size += cost
            if not LIST_ITEM.match(block.text):
                lead = list_heading(before, block.text, 80, count) or lead
            before = block.text
        if caption:
            held.append((caption, section.blocks[-1].page))
            size += count(caption)
    flush()

    for figure in doc.figures:
        mentions: list[str] = []
        room = target - count(figure.caption)
        for mention in figure.mentions:
            piece = next(_split_text(_around(mention, figure.label), max(room, 40), count), "")
            if piece and count(piece) <= room:
                mentions.append(piece)
                room -= count(piece)
        text = "\n".join([figure.caption, *mentions])
        section = f"{doc.doc_id}/f{figure.label.split()[-1]}"
        add(section, [figure.label], "figure", text, (figure.page, figure.page))
    return chunks


def _around(paragraph: str, label: str) -> str:
    """The sentences that mention a figure, plus the one after each."""
    number = re.escape(label.split()[-1])
    sentences = SENTENCE.split(paragraph)
    keep: set[int] = set()
    for i, sentence in enumerate(sentences):
        if re.search(rf"\b{number}\b", sentence):
            keep.update((i, i + 1))
    return " ".join(s for i, s in enumerate(sentences) if i in keep) or paragraph
