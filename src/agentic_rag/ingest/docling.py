"""The careful parser: Docling's layout and table models. Slow without a GPU."""

import re
from pathlib import Path

from .figures import attach_mentions, figure_label
from .layout import CONTENTS_ENTRY, NUMBERED, _depth
from .model import Block, ParsedDocument

_converters: dict[int, object] = {}


def _converter(threads: int):
    if threads not in _converters:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(do_ocr=False)
        options.accelerator_options.num_threads = threads
        _converters[threads] = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )
    return _converters[threads]


def compact_row(cells: list[str]) -> str:
    """Docling repeats a merged cell in every column it covers; once is enough."""
    kept: list[str] = []
    for cell in (re.sub(r"\s+", " ", str(c)).strip() for c in cells):
        if not kept or cell != kept[-1] or len(cell) < 12:
            kept.append(cell)
    return " | ".join(kept)


def parse(path: Path, doc_id: str, max_pages: int | None = 300, threads: int = 4) -> ParsedDocument:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    total = len(pdf)
    pdf.close()
    read = min(total, max_pages or total)
    result = _converter(threads).convert(path, page_range=(1, read)).document
    blocks: list[Block] = []
    boxes: dict[tuple[int, str], tuple] = {}
    for item, _ in result.iterate_items():
        label = str(getattr(item.label, "value", item.label))
        page = item.prov[0].page_no if item.prov else (blocks[-1].page if blocks else 1)
        if label == "table":
            grid = [[cell.text for cell in row] for row in item.data.grid]
            rows = [compact_row(row) for row in grid]
            if any(CONTENTS_ENTRY.search(r) for r in rows[:5]):
                continue
            blocks.append(Block("table", "\n".join(rows), page))
        elif label == "picture":
            caption = item.caption_text(result)
            if caption and item.prov:
                box = item.prov[0].bbox
                boxes[(page, figure_label(caption))] = (box.l, box.b, box.r, box.t)
        elif label in ("section_header", "title"):
            number = NUMBERED.match(item.text)
            depth = _depth(number["number"]) if number else 1
            blocks.append(Block("heading", item.text, page, depth))
        elif label == "caption":
            blocks.append(Block("caption", item.text, page))
        elif label not in ("page_header", "page_footer", "document_index") and item.text.strip():
            blocks.append(Block("text", item.text, page))
    # Docling may list a table's caption after the table; put it in front.
    for i in range(1, len(blocks)):
        a, b = blocks[i - 1], blocks[i]
        is_caption = b.kind == "caption" and b.text.lower().startswith("table")
        if a.kind == "table" and is_caption and (i < 2 or blocks[i - 2].kind != "caption"):
            blocks[i - 1], blocks[i] = b, a
    return attach_mentions(ParsedDocument(doc_id, "docling", total, blocks, [], read), boxes)
