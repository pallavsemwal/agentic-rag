"""Measure how readable downloaded PDFs are, without OCR."""

import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium

WORD = re.compile(r"[A-Za-z]{3,}")
MIN_CHARS = 100  # below this a page counts as having no usable text
MAX_PAGES = 40  # evenly spaced pages read per document, to keep the check fast


def inspect_pdf(path: Path) -> dict:
    """Page count, share of pages without text, table captions and word counts."""
    try:
        pdf = pdfium.PdfDocument(path)
        pages = len(pdf)
        step = max(1, -(-pages // MAX_PAGES))
        texts = [pdf[i].get_textpage().get_text_bounded() for i in range(0, pages, step)]
        first = pdf[0].get_size() if pages else (0, 0)
    except Exception as exc:  # noqa: BLE001 - pdfium raises several types for damaged files
        return {"error": f"{type(exc).__name__}: {exc}"}
    chars = [len(t.strip()) for t in texts]
    joined = "\n".join(texts)
    return {
        "pages": pages,
        "read": len(texts),
        "landscape": first[0] > first[1],
        "empty_share": sum(c < MIN_CHARS for c in chars) / max(1, len(chars)),
        "chars_per_page": sum(chars) / max(1, len(chars)),
        "tables": len(
            set(re.findall(r"^\s*table\s+([\dIVX]+[-.\d]*)", joined, re.IGNORECASE | re.MULTILINE))
        ),
        "words": Counter(w.lower() for w in WORD.findall(joined)),
    }


def inspect_all(paths: list[Path], workers: int = 4) -> list[dict]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(inspect_pdf, paths, chunksize=2))


def vocabulary(results: list[dict], min_docs: int = 3) -> set[str]:
    """Words found in several documents; a stand-in for a technical dictionary."""
    seen = Counter(w for r in results if "words" in r for w in r["words"])
    return {w for w, n in seen.items() if n >= min_docs}


def unknown_share(words: Counter, vocab: set[str]) -> float | None:
    """Share of word occurrences outside the vocabulary. High values suggest bad OCR."""
    total = sum(words.values())
    return sum(n for w, n in words.items() if w not in vocab) / total if total else None
