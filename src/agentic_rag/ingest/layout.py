"""Rules that turn positioned text lines into headings, paragraphs, tables and captions.

Kept free of any PDF library so the rules can be tested on plain lines.
"""

import itertools
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median

from .model import Block

CAPTION = re.compile(
    r"^(?P<kind>figure|fig\.?|table)\s*(?P<number>[A-Z]?-?\d+(?:[-.]\d+)*[a-z]?|[IVX]+)\b"
    r"(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
NUMBERED = re.compile(
    r"^(?P<number>(?:[A-Z]\.)?\d{1,2}(?:\.\d{1,3})*|[A-Z](?:\.\d+)+|[IVX]+)[.)]?\s+\S"
)
APPENDIX = re.compile(r"^(?:appendix|annex)\s+[A-Z0-9]\b", re.IGNORECASE)
NAMED = re.compile(
    r"^(?:abstract|summary|executive summary|introduction|background|nomenclature|symbols|"
    r"acronyms.*|foreword|methods?|methodology|experimental (?:setup|procedure|methods?)|"
    r"results(?: and discussion)?|discussion|conclusions?|concluding remarks|"
    r"acknowledge?ments?|references|bibliography)$",
    re.IGNORECASE,
)
CONTENTS_ENTRY = re.compile(
    r"(?:\.\s?){4,}\s*[\divxlc]*\s*$|(?:…\s*){2,}[\divxlc]*\s*$", re.IGNORECASE
)
CONTENTS_TITLE = re.compile(
    r"^(?:table of )?contents(?: \(continued\))?$|^list of (?:figures|tables|appendices)$",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"[.!?:;][\"')\]”’]*$")

# Copies bought through a document reseller carry a barcode and a licence line, with the
# buyer's name, on every page.
STAMP = re.compile(
    r"-*[`,-]*`[`,-]{8,}|Copyright NASA(?= Provided by|$)|Copyright National Aeronautics and Space Administration.*$|"
    r"Provided by (?:IHS|Accuris)\b|Licensee=.*?(?=No reproduction|Not for|$)|"
    r"No reproduction or networking permitted without license from \w+|"
    r"Not for Resale,?\s*[\d/]*\s*[\d:]*\s*(?:M[DS]T)?"
)


@dataclass
class Line:
    text: str
    page: int
    left: float
    right: float
    bottom: float
    top: float
    size: float = 0.0
    bold: bool = False


def _shape(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text)).strip().lower()


def drop_running_lines(lines: list[Line], heights: dict[int, float], pages: int) -> list[Line]:
    """Remove page headers and footers: the same words near an edge on many pages."""
    if pages < 3:
        return lines

    edges: set[int] = set()
    by_page: dict[int, list[Line]] = {}
    for line in lines:
        by_page.setdefault(line.page, []).append(line)
    for found in by_page.values():
        ordered = sorted(found, key=lambda line: line.bottom)
        edges.update(id(line) for line in ordered[:3] + ordered[-3:])

    def at_edge(line: Line) -> bool:
        height = heights[line.page]
        margin = max(height * 0.12, 85)  # an inch-high header is a bigger share when landscape
        return id(line) in edges and (line.bottom > height - margin or line.top < margin)

    seen = Counter(
        shape for shape, _ in {(_shape(line.text), line.page) for line in lines if at_edge(line)}
    )
    limit = max(3, min(pages * 0.15, 20))
    return [
        line
        for line in lines
        if not (
            line.page > 1  # the title page prints the document number where headers go
            and at_edge(line)
            and (
                seen[_shape(line.text)] >= limit
                or re.fullmatch(r"[-–\s]*(\d+|[ivxl]+)[-–\s]*", line.text)
            )
        )
    ]


def body_style(lines: list[Line]) -> tuple[float, bool, float]:
    """Font size, boldness and line width of ordinary text, weighted by characters."""
    sizes: Counter = Counter()
    bold: Counter = Counter()
    for line in lines:
        sizes[round(line.size * 2) / 2] += len(line.text)
        bold[line.bold] += len(line.text)
    if not sizes:
        return 0.0, False, 0.0
    size = sizes.most_common(1)[0][0]
    long_lines = sorted(len(line.text) for line in lines if len(line.text) > 30)
    return (
        size,
        bold[True] > bold[False],
        long_lines[int(len(long_lines) * 0.6)] if long_lines else 60,
    )


def heading_level(
    line: Line, size: float, body_bold: bool, bookmarks: dict[str, int], isolated: bool
) -> int:
    """0 when the line is not a heading, otherwise its depth."""
    text = line.text.strip()
    letters = [c for c in text if c.isalpha()]
    readable = len(letters) >= 0.6 * len(text.replace(" ", ""))
    if not readable or not re.search(r"[A-Za-z]{4}", text):
        return 0  # stray labels and scanning noise
    if len(text) > 130 or len(letters) < 3 or CAPTION.match(text) or CONTENTS_ENTRY.search(text):
        return 0
    if (level := bookmarks.get(_key(text))) is not None:
        number = NUMBERED.match(text)
        return _depth(number["number"]) if number else level + 1
    stands_out = (line.bold and not body_bold) or line.size > size * 1.12
    caps = sum(c.isupper() for c in letters) / len(letters) > 0.9
    if text.endswith((",", ";", "-")) or (text.endswith(".") and len(text) > 60):
        return 0
    if number := NUMBERED.match(text):
        # A numbered list item looks the same as a heading unless something sets it apart.
        rest = text[number.end() - 1 :]
        if rest[:1].isupper() and (stands_out or (caps and isolated)):
            return _depth(number["number"])
        return 0
    if APPENDIX.match(text) and len(text) < 90 and (stands_out or isolated):
        return 1
    if NAMED.match(text.rstrip(":.")) and (stands_out or isolated or caps):
        return 1
    if not text[0].isupper() or text.endswith("."):
        return 0
    if line.size > size * 1.12 and len(text) < 100:
        return 1
    if line.bold and not body_bold and isolated and len(text) < 90:
        return 2
    return 0


def _is_certain(line: Line, size: float, bookmarks: dict[str, int]) -> bool:
    text = line.text.strip()
    return bool(
        _key(text) in bookmarks
        or NUMBERED.match(text)
        or APPENDIX.match(text)
        or NAMED.match(text.rstrip(":."))
        or line.size > size * 1.12
    )


def _depth(number: str) -> int:
    parts = [p for p in number.split(".") if p]
    return 1 if len(parts) == 2 and parts[1] == "0" else len(parts)  # "4.0" is a top section


def _key(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def _is_prose(line: Line, width: float) -> bool:
    words = line.text.split()
    if not words:
        return False
    numeric = sum(any(c.isdigit() for c in w) for w in words) / len(words)
    return len(line.text) > width * 0.75 and numeric < 0.3


def build_blocks(lines: list[Line], bookmarks: dict[str, int] | None = None) -> list[Block]:
    """Group lines, already in reading order, into blocks."""
    bookmarks = {_key(k): v for k, v in (bookmarks or {}).items() if len(_key(k)) > 3}
    lines = [line for line in lines if line.text.strip()]
    size, body_bold, width = body_style(lines)
    gaps = [
        a.bottom - b.bottom
        for a, b in itertools.pairwise(lines)
        if a.page == b.page and 0 < a.bottom - b.bottom < 40
    ]
    spacing = median(gaps) if gaps else 12.0
    words = Counter(w for line in lines for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", line.text))

    repeats = Counter(line.text.strip() for line in lines)

    listed = Counter(line.page for line in lines if CONTENTS_ENTRY.search(line.text))

    blocks: list[Block] = []
    current: list[Line] = []
    kind = "text"
    level = 0
    in_contents = False
    misses = 0

    def flush() -> None:
        nonlocal current, kind, misses
        if current:
            if kind == "table":
                text = "\n".join(line.text.strip() for line in current).replace("\x02", "-")
            else:
                text = join_lines([line.text for line in current], words)
            blocks.append(Block(kind, text, current[0].page, level if kind == "heading" else 0))
        current, kind, misses = [], "text", 0

    for i, line in enumerate(lines):
        text = line.text.strip()
        previous = lines[i - 1] if i else None
        following = lines[i + 1] if i + 1 < len(lines) else None
        gap = (
            previous.bottom - line.bottom
            if previous and previous.page == line.page
            else spacing * 3
        )
        after = (
            line.bottom - following.bottom
            if following and following.page == line.page
            else spacing * 3
        )
        isolated = not 0 < gap < spacing * 1.35 and not 0 < after < spacing * 1.2

        if CONTENTS_TITLE.match(text):
            flush()
            in_contents = True
            continue
        if CONTENTS_ENTRY.search(text):
            flush()
            continue
        if listed[line.page] >= 3 and not _is_prose(line, width):
            continue  # the rest of a contents page: wrapped titles and column names
        if in_contents and (re.search(r"\s\d{1,3}$|\s[ivxl]+$", text) or len(text) < 12):
            continue

        caption = CAPTION.match(text)
        if caption and _starts_caption(caption["rest"], line, size, body_bold, gap, spacing):
            flush()
            in_contents = False
            kind = "caption"
            current = [line]
            continue
        found = heading_level(line, size, body_bold, bookmarks, isolated)
        if found and kind == "table" and not _is_certain(line, size, bookmarks):
            found = 0  # a bold column title
        if found and repeats[text] >= 4:
            found = 0  # a form label or axis title, not a section
        if found:
            in_contents = False
            # A long heading wraps: same look, next line, and no number of its own.
            if (
                kind == "heading"
                and current
                and 0 < gap < spacing * 1.6
                and abs(line.size - current[-1].size) < 0.6
                and line.bold == current[-1].bold
                and not NUMBERED.match(text)
            ):
                current.append(line)
                continue
            flush()
            kind, level, current = "heading", found, [line]
            continue
        if kind == "heading":
            flush()
        if kind == "caption":
            whole = " ".join(item.text for item in current)
            wraps = len(current[-1].text) > width * 0.6
            same_look = line.bold == current[-1].bold and abs(line.size - current[-1].size) < 0.6
            close = 0 < gap < spacing * 1.35
            if close and wraps and same_look and not SENTENCE_END.search(whole):
                current.append(line)
                continue
            table = whole.lower().startswith("table")
            flush()
            if table and not _is_prose(line, width):
                kind = "table"
        if kind == "table":
            misses = misses + 1 if _is_prose(line, width) else 0
            if misses >= 2 or (misses and gap > spacing * 1.8):
                back = current[-1] if misses >= 2 else None
                if back:
                    current.pop()
                flush()
                current = [back] if back else []
            current.append(line)
            continue
        if current and _new_paragraph(current[-1], line, gap, spacing):
            flush()
        in_contents = False
        current.append(line)
    flush()
    return blocks


def _starts_caption(
    rest: str, line: Line, size: float, body_bold: bool, gap: float, spacing: float
) -> bool:
    """Tell "Figure 3. Test setup" from a sentence that begins "Figure 3 shows"."""
    rest = rest.strip()
    if rest.startswith(","):
        return False
    if re.match(r"^[.:)—–-]", rest):
        return True
    if (line.bold and not body_bold) or 0 < line.size < size * 0.93:
        return True
    return (not rest or rest[0].isupper()) and not 0 < gap < spacing * 1.25


def _new_paragraph(previous: Line, line: Line, gap: float, spacing: float) -> bool:
    if line.page != previous.page or gap <= 0:  # next page or next column
        return bool(SENTENCE_END.search(previous.text.strip()))
    if gap > spacing * 1.45:
        return True
    return line.left > previous.left + 8 and bool(SENTENCE_END.search(previous.text.strip()))


def join_lines(texts: list[str], words: Counter | None = None) -> str:
    """Join wrapped lines, putting words split by a hyphen back together.

    The document itself decides: "non-" + "crystalline" keeps its hyphen if the hyphenated
    form is the one used elsewhere in the document.
    """
    words = words or Counter()
    out = ""
    for text in texts:
        text = re.sub(r"\s+", " ", text).strip()
        split = re.search(r"([A-Za-z]+)[-\u00ad\x02\ufffe]$", out)
        start = re.match(r"[a-z]+", text)
        if split and start:
            whole, hyphenated = split[1] + start[0], f"{split[1]}-{start[0]}"
            keep = words[hyphenated] > words[whole]
            out = out[:-1] + ("-" if keep else "") + text
        elif re.search(r"[-\x02\ufffe]$", out):
            out = re.sub(r"[\x02\ufffe]$", "-", out) + text
        else:
            out = f"{out} {text}" if out else text
    return out
