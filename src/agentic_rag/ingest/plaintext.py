"""Reports that NASA offers only as extracted text. No page numbers, fonts or figures."""

import re
from pathlib import Path

from .figures import attach_mentions
from .layout import CAPTION, CONTENTS_ENTRY, NUMBERED, _depth, join_lines
from .model import Block, ParsedDocument

PAGE_FOOTER = re.compile(r"\bpage (\d+) of \d+", re.IGNORECASE)


def parse(path: Path, doc_id: str, max_pages: int | None = None) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    seen: dict[str, int] = {}
    for line in lines:
        seen[line] = seen.get(line, 0) + 1
    blocks: list[Block] = []
    page = 1
    for line in lines:
        footer = PAGE_FOOTER.search(line)
        if footer:
            page = int(footer[1])
            continue
        if not line or CONTENTS_ENTRY.search(line) or (seen[line] >= 5 and len(line) > 3):
            continue
        number = NUMBERED.match(line)
        short = len(line) < 90 and not line.endswith((".", ",", ";"))
        last = blocks[-1] if blocks else None
        if number and short and line[number.end() - 1].isupper():
            blocks.append(Block("heading", line, page, _depth(number["number"])))
        elif (caption := CAPTION.match(line)) and re.match(r"\s*[.:)–—-]", caption["rest"]):
            blocks.append(Block("caption", line, page))
        elif last and last.kind == "text" and not re.search(r"[.!?:]$", last.text):
            last.text = join_lines([last.text, line])
        else:
            blocks.append(Block("text", line, page))
    return attach_mentions(ParsedDocument(doc_id, "text", page, blocks, [], page))
