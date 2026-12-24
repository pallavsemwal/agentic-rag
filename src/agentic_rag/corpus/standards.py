"""List NASA technical standards, with current and superseded files."""

import re
from urllib.parse import unquote, urljoin

from bs4 import BeautifulSoup

from .http import PoliteClient
from .manifest import Document

SITE = "https://standards.nasa.gov"


def parse_listing(html: str) -> list[dict]:
    """Rows of the 'all standards' table."""
    rows = []
    for tr in BeautifulSoup(html, "html.parser").select("table tr"):
        link = tr.select_one("td a[href^='/standard/']")
        if link is None:
            continue

        def cell(name: str, tr=tr) -> str:
            node = tr.select_one(f"td.views-field-{name}")
            return node.get_text(" ", strip=True) if node else ""

        rows.append(
            {
                "number": cell("field-std-document-number"),
                "version": cell("field-std-document-version"),
                "title": cell("title"),
                "date": cell("field-document-date"),
                "page": urljoin(SITE, link["href"]),
            }
        )
    return rows


def parse_files(html: str) -> list[dict]:
    """Public PDFs on a standard's page; superseded ones sit under the history field."""
    soup = BeautifulSoup(html, "html.parser")
    files, seen = [], set()
    for link in soup.select("main a[href]"):
        href = link["href"]
        if not href.lower().split("?")[0].endswith(".pdf") or href in seen:
            continue
        seen.add(href)
        in_history = link.find_parent(class_=re.compile(r"--name-field-.*history")) is not None
        files.append({"url": urljoin(SITE, href), "superseded": in_history})
    return files


def collect(client: PoliteClient) -> list[Document]:
    listing, page = {}, 0
    while True:
        response = client.get(f"{SITE}/all-standards?page={page}")
        response.raise_for_status()
        new = [r for r in parse_listing(response.text) if r["page"] not in listing]
        if not new:
            break
        listing.update({r["page"]: r for r in new})
        page += 1
    docs = []
    for row in listing.values():
        response = client.get(row["page"])
        files = parse_files(response.text) if response.status_code == 200 else []
        slug = row["page"].rsplit("/", 1)[-1]
        if not files:
            docs.append(_document(row, slug, None, 0))
        docs.extend(_document(row, slug, file, i) for i, file in enumerate(files))
    return docs


def _document(row: dict, slug: str, file: dict | None, index: int) -> Document:
    return Document(
        doc_id=f"{slug}#{index}",
        source="standards",
        title=row["title"],
        urls=[file["url"]] if file else [],
        path=f"raw/standards/{slug}__{index}.pdf",
        date=row["date"],
        doc_type="STANDARD",
        status="pending" if file else "failed",
        error="" if file else "no public file listed",
        extra={
            "number": row["number"],
            "current_version": row["version"],
            "superseded": bool(file and file["superseded"]),
            "file_name": unquote(file["url"].rsplit("/", 1)[-1]) if file else "",
        },
    )
