"""Find names of documents in text: "NASA-STD-5001B", "MIL-STD-461F", "NASA/TM-2013-217380".

Each name is given in one fixed spelling with its edition apart, so that "NASA STD 5001 Rev B" and
"NASA-STD-5001B" are the same standard in the same revision.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

DASHES = re.compile(r"[\u2010-\u2015\u2212\u2500]")
REVISION = re.compile(r",?\s*\(?\bRev(?:ision|\.)?\s*([A-Z])\b(?!\.?[a-z])")
VOLUME = re.compile(r"[,_\-/ ]*\bVol(?:ume|\.)?[ _]?\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Name:
    kind: str  # NASA standard | NASA directive | NASA report | NTRS record | other standard
    number: str  # without the edition
    edition: str  # a revision letter or a year, "" if none is given
    text: str  # as printed
    start: int


STANDARD = re.compile(
    r"\bNASA[- ]{0,2}(?P<type>STD|HDBK|SPEC|Standard|Handbook)[- ]{0,2}(?:\(I\)-?)?"
    r"(?P<digits>\d{4,}(?:\.\d+)?(?:-\d(?!\d))?)(?P<edition>[A-Z])?(?![A-Za-z\d])"
)
LONG = {"Standard": "STD", "Handbook": "HDBK"}
DIRECTIVE = re.compile(
    r"\b(?P<type>NPR|NPD)[- ]?(?P<digits>\d{4}\.\d+)(?P<edition>[A-Z])?(?![A-Za-z\d])"
)
REPORT = re.compile(
    r"\bNASA[-/ ]{0,2}(?P<type>TM|TP|CR|TN|RP|SP|CP|TR|TT)(?P<series>[- ]{0,2}[A-Z](?=[- ]{0,2}\d))?"
    r"[-/ ]{0,3}(?P<digits>\d{2,}(?:-\d{2,})*)(?![\d.]*\d)"
)
RECORD = re.compile(r"(?<![\w/-])(?P<digits>(?:19|20)\d{2}0\d{6})(?![\d-])")
AIAA_PAPER = re.compile(
    r"\bAIAA[- ]{0,2}(?:Paper[- ]{0,2})?(?:No\.? ?)?(?P<digits>(?:19|20)?\d{2}-\d{3,5})(?!\d)",
    re.IGNORECASE,
)
# Standards of other organisations. The edition is a letter for some and a year for others.
OTHERS = [
    re.compile(p)
    for p in (
        r"\b(?P<number>(?:MIL|DOD|FED|MSFC|KSC|GSFC|JSC|LPR|GEVS)[- ](?:STD|HDBK|SPEC|PRF|DTL|[A-Z]{1,3})[- ]\d+(?:-\d+)?)(?P<edition>[A-Z])?(?![A-Za-z\d])",
        r"\b(?P<number>(?:SSP|JSC)[- ]\d{5})(?P<edition>[A-Z])?(?![A-Za-z\d])",
        r"\b(?P<number>ASTM[- ][A-G]\d{1,4})(?:/[A-G]\d+)?M?(?:-(?P<edition>\d{2}(?:\d{2})?))?(?![A-Za-z\d])",
        r"\b(?P<number>ISO(?:/IEC|/TS|/TR)?[- ]\d{3,5}(?:-\d{1,2}(?!\d))?)(?:[:-](?P<edition>(?:19|20)\d{2}))?(?![A-Za-z\d])",
        r"(?<![/\w])(?P<number>IEC[- ]\d{5}(?:-\d+)*)(?::(?P<edition>(?:19|20)\d{2}))?(?![A-Za-z\d])",
        r"\b(?P<number>SAE[- ](?:AMS|ARP|AIR|AS|EIA|CMH|J)-?(?:[A-Z]-)?\d+(?:-\d+)?)(?P<edition>[A-Z])?(?![A-Za-z\d])",
        r"\b(?:ANSI/)?(?P<number>AIAA[- ][SGR]-\d{3})[A-Z]?(?:-(?P<edition>(?:19|20)\d{2}))?(?![A-Za-z\d])",
        r"\b(?P<number>ANSI(?:/[A-Z]{2,5})*[- ][A-Z]{1,3}\d+(?:\.\d+)*)(?:-(?P<edition>(?:19|20)\d{2}))?(?![A-Za-z\d])",
        r"\b(?P<number>(?:NFPA|IEEE|ASME|IPC)[- ](?:Std\.? )?(?:[A-Z]{1,2}[- .]?)?\d+(?:[.-]\d+(?!\d{3}))*[A-Z]?)(?:[:-](?P<edition>(?:19|20)\d{2}))?(?![A-Za-z\d])",
        r"\b(?P<number>ECSS-(?:[A-Z]{1,3}-){1,3}\d+(?:-\d+)*)(?P<edition>[A-Z])?(?![A-Za-z\d])",
        r"\b(?P<number>\d{1,2} CFR(?: Part)? \d+)(?P<edition>)",
    )
]  # fmt: skip


def report_number(text: str) -> str:
    """ "NASA/TM--2000-209793", "NASA TM 2000-209793/VOL2" as "TM-2000-209793", "...-V2"."""
    text = DASHES.sub("-", text)
    if m := REPORT.search(text):
        volume = VOLUME.match(text, m.end())
        series = re.sub(r"[- ]", "", m["series"] or "")
        number = "-".join(filter(None, [m["type"], series, m["digits"]]))
        return number + (f"-V{int(volume[1])}" if volume else "")
    if m := AIAA_PAPER.search(text):
        return aiaa(m["digits"])
    return ""


def aiaa(digits: str) -> str:
    """AIAA papers up to 1999 are printed with two digits of the year or with four."""
    year, _, paper = digits.partition("-")
    year = year if len(year) == 4 else f"{'19' if int(year) > 50 else '20'}{year}"
    return f"AIAA-{year}-{int(paper)}"


def find(text: str) -> Iterator[Name]:
    """Every document named in the text, in no particular order."""
    text = DASHES.sub("-", text)

    def edition(m: re.Match) -> str:
        after = REVISION.match(text, m.end())
        return m["edition"] or (after[1] if after else "")

    for m in STANDARD.finditer(text):
        volume = VOLUME.match(text, m.end())
        kind = LONG.get(m["type"], m["type"])
        number = f"NASA-{kind}-{m['digits']}" + (f" Volume {volume[1]}" if volume else "")
        letter = m["edition"] or ""
        if not letter and (after := REVISION.match(text, volume.end() if volume else m.end())):
            letter = after[1]
        yield Name("NASA standard", number, letter, m[0], m.start())
    for m in DIRECTIVE.finditer(text):
        yield Name("NASA directive", f"{m['type']} {m['digits']}", edition(m), m[0], m.start())
    for m in REPORT.finditer(text):
        number = report_number(text[m.start() : m.end() + 12])
        yield Name("NASA report", number, "", m[0], m.start())
    for m in AIAA_PAPER.finditer(text):
        yield Name("AIAA paper", aiaa(m["digits"]), "", m[0], m.start())
    for m in RECORD.finditer(text):
        yield Name("NTRS record", m["digits"], "", m[0], m.start())
    for pattern in OTHERS:
        for m in pattern.finditer(text):
            number = re.sub(
                r"^(ASTM|ISO|IEC|SSP|JSC|SAE|ANSI|AIAA|NFPA|IEEE|ASME)-", r"\1 ", m["number"]
            )
            if number.startswith(("MIL", "DOD", "FED", "MSFC", "KSC", "GSFC", "JSC S")):
                number = number.replace(" ", "-")
            yield Name("other standard", number, edition(m), m[0], m.start())
