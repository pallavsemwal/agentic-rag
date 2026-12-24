"""What every parser produces, whichever library reads the PDF."""

from dataclasses import asdict, dataclass, field


@dataclass
class Block:
    """One heading, paragraph, table or caption, in reading order. Pages count from 1."""

    kind: str  # heading | text | table | caption
    text: str
    page: int
    level: int = 0  # headings only, 1 is the top


@dataclass
class Figure:
    """A captioned figure. The picture is cut from the PDF on demand, using page and box."""

    label: str  # "Figure 3"
    caption: str
    page: int
    box: tuple[float, float, float, float] | None = None  # left, bottom, right, top in points
    mentions: list[str] = field(default_factory=list)  # paragraphs that refer to it


@dataclass
class ParsedDocument:
    doc_id: str
    parser: str
    pages: int
    blocks: list[Block] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    pages_read: int = 0  # below `pages` when the page cap cut the document
    empty_pages: int = (
        0  # pages with almost no readable text: scans, full-page images, broken fonts
    )

    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ParsedDocument":
        data = dict(data)
        data["blocks"] = [Block(**b) for b in data["blocks"]]
        data["figures"] = [
            Figure(**{**f, "box": tuple(f["box"]) if f["box"] else None}) for f in data["figures"]
        ]
        return cls(**data)
