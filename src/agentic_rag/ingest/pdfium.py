"""The fast parser: pdfium text plus layout rules. No model, no GPU, dozens of pages a second."""

import ctypes
import math
import re
from pathlib import Path

import pypdfium2 as pdfium
from pypdfium2 import raw

from .figures import attach_mentions, figure_label
from .layout import CAPTION, STAMP, Line, build_blocks, drop_running_lines
from .model import Figure, ParsedDocument

EMPTY_PAGE = 50  # characters

# Word's Symbol font arrives as private characters U+F020 to U+F0FF. These are the ones that
# carry meaning in a report: Greek letters, limits, tolerances and degrees.
SYMBOLS = {
    0xF000 + ord(latin): greek
    for latin, greek in zip(
        "abgdezhqiklmnxoprstufcywABGDEZHQIKLMNXOPRSTUFCYW",
        "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        strict=True,
    )
}
SYMBOLS |= {0xF000 + ord(c): c for c in "0123456789()+=,./<>[]%{}|"}
SYMBOLS |= {
    0xF02D: "-", 0xF0A3: "≤", 0xF0B0: "°", 0xF0B1: "±", 0xF0B3: "≥", 0xF0B4: "×", 0xF0B7: "•",
    0xF0B9: "≠", 0xF0BB: "≈", 0xF0A5: "∞", 0xF0D7: "·", 0xF0D2: "®", 0xF0E5: "Σ", 0xF0F2: "∫",
}  # fmt: skip


def is_garbled(codes: list[int]) -> bool:
    """Some PDFs embed fonts without saying which letter is which; the text is then noise."""
    visible = [c for c in codes if c not in (2, 9, 10, 13, 32)]
    odd = sum(c < 32 or c == 0xFFFD for c in visible)
    return len(visible) > EMPTY_PAGE and odd > len(visible) * 0.1


def page_lines(page: pdfium.PdfPage, number: int) -> list[Line]:
    textpage = page.get_textpage()
    count = textpage.count_chars()
    lines: list[Line] = []
    start = 0
    codes = [raw.FPDFText_GetUnicode(textpage.raw, i) for i in range(count)]
    if is_garbled(codes):
        textpage.close()
        return []
    for i in range(count + 1):
        # 2 is pdfium's mark for a hyphen at the end of a line, sometimes without a line break.
        if i < count and codes[i] not in (2, 10, 13):
            continue
        end = i + 1 if i < count and codes[i] == 2 else i
        if end > start and (line := _line(textpage, codes, start, end, number)):
            lines.append(line)
        start = i + 1
    textpage.close()
    return lines


def _line(textpage, codes: list[int], start: int, end: int, page: int) -> Line | None:
    text = "".join(chr(c) for c in codes[start:end] if c not in (0, 0xFFFF))
    # pdfium hands over UTF-16 halves for characters such as italic maths letters.
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    text = re.sub("[\ue000-\uf8ff]", " ", text.translate(SYMBOLS))
    text = re.sub(r"[^\S\x02]+", " ", STAMP.sub(" ", text)).strip()
    if not text:
        return None
    visible = [i for i in range(start, end) if codes[i] > 32]
    if not visible:
        return None
    boxes = [textpage.get_charbox(i, loose=True) for i in {visible[0], visible[-1]}]
    size, bold = 0.0, 0
    samples = [visible[len(visible) * k // 4] for k in range(4)]
    matrix = raw.FS_MATRIX()
    for i in samples:
        scale = 1.0
        if raw.FPDFText_GetMatrix(textpage.raw, i, ctypes.byref(matrix)):
            scale = math.hypot(matrix.c, matrix.d)
        size = max(size, raw.FPDFText_GetFontSize(textpage.raw, i) * scale)
        bold += raw.FPDFText_GetFontWeight(textpage.raw, i) >= 600
    return Line(
        text=text,
        page=page,
        left=min(b[0] for b in boxes),
        right=max(b[2] for b in boxes),
        bottom=min(b[1] for b in boxes),
        top=max(b[3] for b in boxes),
        size=size,
        bold=bold >= 3,
    )


def _bookmarks(pdf: pdfium.PdfDocument) -> dict[str, int]:
    try:
        return {b.get_title(): b.level for b in pdf.get_toc(max_depth=6)}
    except (pdfium.PdfiumError, UnicodeDecodeError):
        return {}


def figure_box(
    page: pdfium.PdfPage, caption: Line, lines: list[Line]
) -> tuple[float, float, float, float] | None:
    """The drawing above a caption, or below it if there is none above."""
    width, height = page.get_size()
    drawn = []
    for item in page.get_objects(max_depth=2):
        if item.type not in (
            raw.FPDF_PAGEOBJ_IMAGE,
            raw.FPDF_PAGEOBJ_PATH,
            raw.FPDF_PAGEOBJ_SHADING,
        ):
            continue
        try:
            left, bottom, right, top = item.get_bounds()
        except pdfium.PdfiumError:
            continue
        whole_page = right - left > width * 0.95 and top - bottom > height * 0.95
        if not whole_page:
            drawn.append((max(left, 0), max(bottom, 0), min(right, width), min(top, height)))
    # Prose and other captions fence the figure in; short lines may be its axis labels.
    fences = [
        line
        for line in lines
        if line is not caption
        and (CAPTION.match(line.text) or len(line.text) > 65)
        and min(line.right, caption.right) - max(line.left, caption.left) > 0
    ]
    above = min((f.bottom for f in fences if f.bottom >= caption.top), default=height * 0.95)
    below = max((f.top for f in fences if f.top <= caption.bottom), default=height * 0.05)
    for low, high in ((caption.top - 2, above + 2), (below - 2, caption.bottom + 2)):
        inside = [d for d in drawn if d[1] >= low - 4 and d[3] <= high + 4 and d[0] < d[2]]
        inside = [d for d in inside if _same_column(d, caption, width)]
        if not inside:
            continue
        left, bottom = min(d[0] for d in inside), min(d[1] for d in inside)
        right, top = max(d[2] for d in inside), max(d[3] for d in inside)
        if right - left > 50 and top - bottom > 40:
            return tuple(round(v, 1) for v in (left, bottom, right, top))
    return None


def _same_column(box, caption: Line, width: float) -> bool:
    middle = (caption.left + caption.right) / 2
    if caption.right - caption.left > width * 0.5 or abs(middle - width / 2) < width * 0.08:
        return True
    return ((box[0] + box[2]) / 2 < width / 2) == (middle < width / 2)


def _is_drawing_text(line: Line, boxes: list[tuple[float, float, float, float]]) -> bool:
    """Axis labels and the like: short lines inside a figure. They would read as headings."""
    x, y = (line.left + line.right) / 2, (line.bottom + line.top) / 2
    return len(line.text) <= 65 and any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)


def parse(path: Path, doc_id: str, max_pages: int | None = 300) -> ParsedDocument:
    pdf = pdfium.PdfDocument(path)
    try:
        total = len(pdf)
        read = min(total, max_pages or total)
        lines: list[Line] = []
        heights: dict[int, float] = {}
        figures: list[Figure] = []
        empty = 0
        for index in range(read):
            page = pdf[index]
            heights[index + 1] = page.get_height()
            found = page_lines(page, index + 1)  # nothing if the page is garbled
            empty += sum(len(line.text) for line in found) < EMPTY_PAGE
            for line in found:
                match = CAPTION.match(line.text)
                if match and match["kind"].lower().startswith("fig"):
                    figures.append(Figure(figure_label(line.text), line.text, index + 1))
                    figures[-1].box = figure_box(page, line, found)
            boxes_here = [f.box for f in figures if f.page == index + 1 and f.box]
            lines.extend(line for line in found if not _is_drawing_text(line, boxes_here))
            page.close()
        blocks = build_blocks(drop_running_lines(lines, heights, read), _bookmarks(pdf))
    finally:
        pdf.close()
    boxes = {(f.page, f.label): f.box for f in figures if f.box}
    doc = ParsedDocument(doc_id, "pdfium", total, blocks, [], read, empty)
    return attach_mentions(doc, boxes)


def cut_figure(path: Path, figure: Figure, scale: float = 2.0):
    """The figure as a PIL image, or the whole page when its outline was not found."""
    pdf = pdfium.PdfDocument(path)
    page = pdf[figure.page - 1]
    width, height = page.get_size()
    crop = (0, 0, 0, 0)
    if figure.box:
        left, bottom, right, top = figure.box
        crop = tuple(max(0, v) for v in (left - 6, bottom - 6, width - right - 6, height - top - 6))
    image = page.render(scale=scale, crop=crop).to_pil()
    pdf.close()
    return image
