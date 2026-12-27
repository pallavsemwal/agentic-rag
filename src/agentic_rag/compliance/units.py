"""Convert between units as reports write them.

Temperatures need care: 10 °C as a reading is 50 °F, but 10 °C as a margin is 18 °F.
"""

import re
from functools import lru_cache

import pint


class UnknownUnit(ValueError):
    pass


ALIASES = {
    "": "dimensionless",
    "fraction": "dimensionless",
    "%": "percent",
    "percent by volume": "percent",
    "% by volume": "percent",
    "ppmv": "ppm",
    "ppm by volume": "ppm",
    "degc": "degC",
    "c": "degC",
    "degf": "degF",
    "f": "degF",
    "deg c": "degC",
    "deg f": "degF",
    "degrees c": "degC",
    "degrees f": "degF",
    "degrees celsius": "degC",
    "degrees fahrenheit": "degF",
    "celsius": "degC",
    "fahrenheit": "degF",
    "psia": "psi",
    "psid": "psi",
    "torr": "torr",
    "mm hg": "mmHg",
    "mmhg": "mmHg",
    "in": "inch",
    "in.": "inch",
    "inches": "inch",
    "hr": "hour",
    "hrs": "hour",
    "mph": "mile / hour",
    "km/hr": "km / hour",
    "kph": "km / hour",
    "fl oz": "fluid_ounce",
    "mil": "thou",
    "mils": "thou",
    "e-": "electrons",
    "e": "electrons",
    "electron": "electrons",
    "electrons rms": "electrons",
    "dba": "dBA",
    "db": "dB_level",
    "db spl": "dB_level",
    "db peak spl": "dB_level",
    "krad(si)": "krad",
    "ohms": "ohm",
    "milliohms": "milliohm",
}
TEMPERATURES = {"degC", "degF", "kelvin", "K"}


@lru_cache(maxsize=1)
def registry() -> pint.UnitRegistry:
    units = pint.UnitRegistry(autoconvert_offset_to_baseunit=False)
    # Decibels are compared as they stand. A-weighted and plain levels are not interchangeable.
    units.define("dB_level = [level]")
    units.define("dBA = [weighted_level]")
    units.define("electrons = [charge_count]")
    return units


def tidy(unit: str) -> str:
    text = re.sub(r"\s+", " ", unit.strip())
    text = text.replace("º", "°").replace("° ", "°").replace("°", "deg")
    text = text.replace("µ", "u").replace("μ", "u").replace("Ω", "ohm").replace("Ω", "ohm")
    if text.lower() in ALIASES:
        return ALIASES[text.lower()]
    if per := re.fullmatch(r"([^/]+)/([^/]+)", text):  # "psi/min", "mmHg / hr"
        return f"{tidy(per[1])} / {tidy(per[2])}"
    return text


def convert(value: float, unit: str, to: str, difference: bool = False) -> float:
    """`difference` marks a margin or a change, not a reading. It only matters for temperatures."""
    source, target = tidy(unit), tidy(to)
    if source.casefold() == target.casefold():
        return value
    if difference and {source, target} <= TEMPERATURES:
        names = {"degC": "delta_degC", "degF": "delta_degF"}
        source, target = names.get(source, source), names.get(target, target)
    units = registry()
    try:
        return float(units.Quantity(value, source).to(target).magnitude)
    except Exception as e:  # pint raises many kinds, from its parser too
        raise UnknownUnit(f"cannot convert {unit!r} to {to!r}") from e
