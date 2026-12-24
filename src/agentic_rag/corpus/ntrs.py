"""Select documents from the NASA Technical Reports Server (NTRS) bulk metadata."""

import gzip
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from .http import PoliteClient
from .manifest import Document

API = "https://ntrs.nasa.gov/api"
REUSABLE = {
    "PUBLIC_USE_PERMITTED",
    "GOV_PUBLIC_USE_PERMITTED",
    "WORK_OF_THE_US_GOV_PUBLIC_USE_PERMITTED",
}
REPORT_TYPES = {
    "TECHNICAL_MEMORANDUM",
    "TECHNICAL_PUBLICATION",
    "CONTRACTOR_REPORT",
    "CONTRACTOR_OR_GRANTEE_REPORT",
    "CONFERENCE_PAPER",
    "SPECIAL_PUBLICATION",
    "WHITE_PAPER",
    "OTHER",
}
# Titles or abstracts that suggest a report checks hardware against a requirement.
VERIFICATION_TERMS = {
    r"fracture control": 3,
    r"(qualification|acceptance|verification|certification|proof|protoflight) test": 3,
    r"test report": 3,
    r"compliance": 2,
    r"requirements? (was|were|is|are)? ?(met|satisfied|verified)": 3,
    r"NASA-STD-\d+": 4,
    r"factors? of safety|margins? of safety|safety factor": 2,
    r"stress analysis report": 3,
    r"specification": 1,
}


def fetch_metadata(client: PoliteClient, years: Iterable[int], folder: Path) -> list[int]:
    """Download yearly metadata files that are not already present. Returns the failed years."""
    folder.mkdir(parents=True, exist_ok=True)
    failed = []
    for year in years:
        target = folder / f"{year}.ndjson.gz"
        if target.exists():
            continue
        response = client.get(f"{API}/docs/ntrs-public-metadata-{year}.ndjson.gz")
        if response.status_code == 200:
            target.write_bytes(response.content)
        else:
            failed.append(year)
    return failed


def records(folder: Path, first: int, last: int) -> Iterator[dict]:
    """Yield records from the yearly files, tagged with their file year."""
    for path in sorted(folder.glob("*.ndjson.gz")):
        year = int(path.name[:4])
        if first <= year <= last:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    record["_year"] = year
                    yield record


def is_usable(record: dict) -> bool:
    """A public report with a document, no copyright flag and no export restriction."""
    rights = record.get("copyright") or {}
    export = record.get("exportControl") or {}
    return (
        record.get("disseminated") == "DOCUMENT_AND_METADATA"
        and record.get("distribution") == "PUBLIC"
        and record.get("stiType") in REPORT_TYPES
        and rights.get("determinationType") in REUSABLE
        and not rights.get("containsThirdPartyMaterial")
        and "YES" not in (export.get("isExportControl"), export.get("ear"), export.get("itar"))
    )


def stratified_sample(rows: Iterable[dict], size: int, seed: int) -> list[dict]:
    """Take turns across (five-year period, report type) groups so no group dominates."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["_year"] // 5, row["stiType"])].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    picked: list[dict] = []
    while len(picked) < size and any(groups.values()):
        for key in order:
            if groups[key] and len(picked) < size:
                picked.append(groups[key].pop())
    return picked


def verification_score(record: dict) -> int:
    title, abstract = record.get("title") or "", record.get("abstract") or ""
    return sum(
        weight
        * (
            2 * bool(re.search(term, title, re.IGNORECASE))
            + bool(re.search(term, abstract, re.IGNORECASE))
        )
        for term, weight in VERIFICATION_TERMS.items()
    )


def published(record: dict) -> str:
    """Publication date. The distribution date is often years later for older reports."""
    dates = [
        p["publicationDate"] for p in record.get("publications") or [] if p.get("publicationDate")
    ]
    return (dates[0] if dates else "")[:10]


def to_document(record: dict, source: str, suffix: str = ".pdf") -> Document:
    """Older records name their file after the record ID; others need a lookup at download time."""
    doc_id = str(record["id"])
    tail = "" if suffix == ".pdf" else suffix
    return Document(
        doc_id=doc_id,
        source=source,
        title=record.get("title") or "",
        urls=[f"{API}/citations/{doc_id}/downloads/{doc_id}.pdf{tail}"],
        path=f"raw/{source}/{doc_id}{suffix}",
        date=published(record),
        doc_type=record["stiType"],
        extra={
            "file_year": record["_year"],
            "center": (record.get("center") or {}).get("code"),
            "rights": (record.get("copyright") or {}).get("determinationType"),
        },
    )


def lookup_urls(client: PoliteClient, doc_id: str, text: bool) -> list[str]:
    """Ask the API for the real file names of a record."""
    response = client.get(f"{API}/citations/{doc_id}/downloads")
    if response.status_code != 200:
        return []
    key = "fulltext" if text else "pdf"
    return [
        "https://ntrs.nasa.gov" + item["links"][key]
        for item in response.json()
        if not item.get("draft") and (item.get("links") or {}).get(key)
    ]
