"""Checks on an answer that need no model: are its numbers and the items it is about in the source?

They compare text with text, so they give the same result every time and can say what is wrong.
They do not understand meaning: a number can be in the source and still answer another question.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .passages import Passage

SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
DASHES = re.compile(r"[\u2010-\u2015\u2212]")

# Unit: what it measures, and its size in the first unit of that kind.
UNITS: dict[str, tuple[str, float]] = {}
for kind, size, names in [
    ("share", 1, "% percent pct"),
    ("length", 1, "m meter meters metre metres"),
    ("length", 1e-2, "cm centimeter centimeters"),
    ("length", 1e-3, "mm millimeter millimeters"),
    ("length", 1e-6, "μm um micron microns micrometer micrometers"),
    ("length", 1e-9, "nm nanometer nanometers"),
    ("length", 1e3, "km kilometer kilometers"),
    ("length", 0.0254, "in inch inches"),
    ("length", 0.3048, "ft foot feet"),
    ("mass", 1, "kg kilogram kilograms"),
    ("mass", 1e-3, "g gram grams"),
    ("mass", 1e-6, "mg milligram milligrams"),
    ("mass", 0.45359237, "lb lbs lbm pound pounds"),
    ("volume", 1, "l liter liters litre litres"),
    ("volume", 1e-3, "ml milliliter milliliters"),
    ("time", 1, "s sec second seconds"),
    ("time", 1e-3, "ms millisecond milliseconds"),
    ("time", 60, "min minute minutes"),
    ("time", 3600, "h hr hrs hour hours"),
    ("time", 86400, "day days"),
    ("power", 1, "w watt watts"),
    ("power", 1e-3, "mw milliwatt milliwatts"),
    ("power", 1e3, "kw kilowatt kilowatts"),
    ("voltage", 1, "v volt volts"),
    ("voltage", 1e-3, "mv millivolt millivolts"),
    ("voltage", 1e3, "kv kilovolt kilovolts"),
    ("current", 1, "a amp amps ampere amperes"),
    ("current", 1e-3, "ma milliamp milliamps"),
    ("resistance", 1, "ω ohm ohms"),
    ("resistance", 1e-3, "mω milliohm milliohms mohm"),
    ("pressure", 1, "pa pascal pascals"),
    ("pressure", 1e3, "kpa"),
    ("pressure", 1e6, "mpa"),
    ("pressure", 133.322, "mmhg torr"),
    ("pressure", 6894.76, "psi psia"),
    ("dose", 1, "krad krads"),
    ("dose", 1e-3, "rad rads"),
    ("temperature in °C", 1, "°c"),
    ("temperature in °F", 1, "°f"),
    ("temperature in K", 1, "k kelvin"),
    ("level", 1, "db decibel decibels"),
    ("frequency", 1, "hz hertz"),
    ("frequency", 1e3, "khz"),
    ("frequency", 1e6, "mhz"),
    ("frequency", 1e9, "ghz"),
]:
    UNITS |= {name: (kind, size) for name in names.split()}

NUMBER = re.compile(
    r"(?<![\w.,])(?P<value>-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|-?\.\d+)"
    r"(?:\s*[x×*]\s*10\s*\^?\s*\(?(?P<power>[-+]?\d+)\)?)?"
    r"(?:\s?-?\s?(?P<unit>%|°\s?[CF]|[A-Za-zμµΩ]+))?"
)
POWER = re.compile(r"[x×*]\s*10\s*\^?\s*\(?([-+]?\d+)")
# Numbers that point somewhere instead of stating a value.
POINTER = re.compile(
    r"\[[^\]]*\d[^\]]*\]|\(\d{1,2}(?:, ?\d{1,2})*\)"
    r"|\b(?:passages?|pages?|pp?\.|tables?|figures?|fig\.|sections?|sec\.|changes?|vol(?:ume|\.)|"
    r"chapter|appendix|item|step|level|sspr)\s*#?\d+(?:\.\d+)*(?:(?:\s*(?:,|and|to|-)\s*)+\d+(?:\.\d+)*)*",
    re.IGNORECASE,
)
ITEM = re.compile(r"\b(?=[\w/-]*[A-Za-z])(?=[\w/-]*\d)[A-Za-z0-9][\w/-]{3,}")
SENTENCE = re.compile(
    r"(?<=[.!?])(?<!\bNo\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bRev\.)(?<!\bVol\.)"
    r"(?<!\bFig\.)\s+(?=[A-Z0-9\"(])"
)


@dataclass(frozen=True)
class Quantity:
    value: float
    digits: int  # after the decimal point, as written
    power: int  # of ten, if written as "14 × 10^-6"
    unit: str  # "" if none that we know
    text: str


def clean(text: str) -> str:
    """One way of writing for dashes, units and powers, including LaTeX such as
    "$12 \\times 10^{-6}/\\text{K}$", which models sometimes write."""
    text = re.sub(r"\\(?:text|mathrm)\s*\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\^\s*\{?\s*\\circ\s*\}?\s*", "°", text).replace("\\times", "×")
    text = re.sub(r"\$(?=\s*×)", "", text)  # but not the $ of a price
    text = re.sub(r"\^\s*\{([^}]*)\}", r"^\1", text)
    text = re.sub(r"(?<=10)([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "^" + m[1].translate(SUPERSCRIPT), text)
    text = DASHES.sub("-", text).replace("µ", "μ").replace("º", "°")
    text = re.sub(r"(?<=\d) \$?(?=10\^)", " × ", text)  # "12 10^-6", with the sign lost
    return re.sub(r"(?<=[A-Za-z])\^[-+]?\d+", "", text)  # the -1 of K^-1 is part of a unit


def claims(answer: str) -> list[str]:
    """The answer sentence by sentence: the unit that is checked and can be removed."""
    return [s.strip() for s in SENTENCE.split(answer.strip()) if s.strip()]


def is_item(token: str) -> bool:
    """A part, document or detector name such as H4RG-20663, not "10-percent" or "3-axis"."""
    return bool(re.match(r"[A-Za-z]", token)) and bool(re.search(r"\d", token))


def quantities(text: str, pointers: bool = False) -> list[Quantity]:
    """The numbers stated in a text. `pointers` keeps those of tables, sections and citations."""
    text = clean(text) if pointers else POINTER.sub(" ; ", clean(text))
    text = ITEM.sub(lambda m: " ; " if is_item(m[0]) else m[0], text)
    # "17-19 days" is a range, not 17 and minus 19.
    text = re.sub(r"(?<=\d)(?<![x×*]10)(?<![x×*]\s10)\s?-\s?(?=\d)", " to ", text)
    found = []
    for m in NUMBER.finditer(text):
        power = int(m["power"] or 0)
        value = float(m["value"].replace(",", "")) * 10.0**power
        unit = re.sub(r"\s", "", m["unit"] or "").lower()
        digits = len(m["value"].partition(".")[2])
        found.append(Quantity(value, digits, power, unit if unit in UNITS else "", m[0].strip()))
    return found


def close(a: float, b: float, tolerance: float = 1e-6) -> bool:
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def matches(stated: Quantity, source: Quantity) -> bool:
    """Same value and unit, or the source rounded or converted. A source number without a unit we
    know, as in most table cells, matches on its value alone."""
    if stated.unit and source.unit:
        (kind, size), (source_kind, source_size) = UNITS[stated.unit], UNITS[source.unit]
        if kind != source_kind:
            return False
        if size != source_size:
            return close(stated.value * size, source.value * source_size, 0.01)
    if close(stated.value, source.value):
        return True
    precise = len(str(abs(int(stated.value)))) + stated.digits >= 2
    return (
        precise
        and stated.digits < source.digits
        and (abs(stated.value - source.value) <= 0.5 * 10**-stated.digits)
    )


def unsupported_numbers(claim: str, question: str, passages: Iterable[Passage]) -> list[str]:
    """Numbers in the claim that are neither in the passages nor in the question."""
    texts = [question, *(p.searchable for p in passages)]  # without the page numbers
    sources = [q for text in texts for q in quantities(text, pointers=True)]
    powers = {int(p) for text in texts for p in POWER.findall(clean(text))}

    def supported(stated: Quantity) -> bool:
        if any(matches(stated, source) for source in sources):
            return True
        # A table can hold 14 under the heading "×10^-6/°C".
        bare = stated.value / 10.0**stated.power
        return stated.power in powers and any(close(bare, s.value) for s in sources)

    return [q.text for q in quantities(claim) if not supported(q)]


def squeeze(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", clean(text).lower())


def in_source(name: str, source: str) -> bool:
    """ "NASA-STD-5001A" is also found as "NASA-STD-5001 Revision A"."""
    name = squeeze(name)
    revision = re.fullmatch(r"(.*std\d+)([a-z])", name)
    return name in source or bool(revision and f"{revision[1]}revision{revision[2]}" in source)


def missing_items(question: str, passages: Iterable[Passage]) -> list[str]:
    """Parts, documents and revisions the question names that no passage mentions."""
    passages = list(passages)
    source = " ".join(squeeze(f"{p.heading} {p.text}") for p in passages)
    names = [t for t in ITEM.findall(clean(question)) if is_item(t)]
    missing = [name for name in names if not in_source(name, source)]
    headings = " ".join(p.heading for p in passages).lower()
    for letter in re.findall(r"\b[Rr]ev(?:ision|\.)?\s+([A-Z])\b", question):
        if f"revision {letter.lower()}" not in headings:
            missing.append(f"Revision {letter}")
    return missing
