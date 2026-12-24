"""Figures are searched through their caption and the paragraphs that refer to them."""

import re

from .layout import CAPTION
from .model import Figure, ParsedDocument

MENTION = re.compile(
    r"\b(?:figures?|figs?\.?)\s*((?:[A-Z]?-?\d+(?:[-.]\d+)*[a-z]?(?:\([a-z]\))?"
    r"(?:\s*(?:,|and|&|or|through|to|–)\s*(?:and\s*)?)?)+)",
    re.IGNORECASE,
)
NUMBER = re.compile(r"[A-Z]?-?\d+(?:[-.]\d+)*", re.IGNORECASE)
MAX_MENTIONS = 3


def figure_label(text: str) -> str:
    match = CAPTION.match(text)
    return f"Figure {match['number']}" if match else ""


def mentioned_numbers(text: str) -> set[str]:
    """ "Figs. 3 and 4" gives {"3", "4"}; "Figures 3 through 5" gives {"3", "4", "5"}."""
    found: set[str] = set()
    for match in MENTION.finditer(text):
        numbers = NUMBER.findall(match[1])
        found.update(n.upper() for n in numbers)
        first, last = (numbers + ["", ""])[:2]
        ranged = len(numbers) == 2 and re.search(r"through|to|–", match[1])
        if ranged and first.isdigit() and last.isdigit() and int(last) - int(first) < 20:
            found.update(str(n) for n in range(int(first), int(last)))
    return found


def attach_mentions(
    doc: ParsedDocument, boxes: dict[tuple[int, str], tuple] | None = None
) -> ParsedDocument:
    """Fill doc.figures from its caption blocks, with the paragraphs that mention each one."""
    boxes = boxes or {}
    figures: dict[str, Figure] = {}
    for block in doc.blocks:
        if block.kind != "caption" or not block.text.lower().startswith("fig"):
            continue
        label = figure_label(block.text)
        key = re.sub(r"[a-z]$", "", label)
        if key not in figures or len(block.text) > len(figures[key].caption) * 3:
            box = boxes.get((block.page, label))
            figures[key] = Figure(label, block.text, block.page, box)
    by_number = {label.split()[-1].upper(): figure for label, figure in figures.items()}
    for block in doc.blocks:
        if block.kind != "text":
            continue
        for number in mentioned_numbers(block.text) & by_number.keys():
            mentions = by_number[number].mentions
            if len(mentions) < MAX_MENTIONS:
                mentions.append(block.text)
    doc.figures = list(figures.values())
    return doc
