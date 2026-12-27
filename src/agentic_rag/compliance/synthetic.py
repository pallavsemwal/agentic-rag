"""Write 100 short test reports against 20 real NASA requirements, with known verdicts.

    python -m agentic_rag.compliance.synthetic eval/compliance/synthetic.jsonl

Five cases per requirement:

    pass     clearly met, in the unit of the standard
    fail     clearly not met, in the unit of the standard
    near     within 2% of the limit, met and not met in turn
    units    reported in another unit; the bare number would often suggest the opposite verdict
    missing  the report gives the goal or a value for something else, but not the result

Every report also holds numbers that must not be used: a design goal, an instrument accuracy and
a second measurement. The factors here are written out by hand and are not shared with units.py,
so an error there cannot hide in the labels. Every report says that it is synthetic.
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

LABEL = "SYNTHETIC TEST REPORT, written for evaluation. Not a NASA document."


@dataclass(frozen=True)
class Subject:
    id: str
    doc_id: str
    page: int
    quote: str  # of the requirement
    standard: str
    item: str
    quantity: str  # "the {quantity} was ..."
    unit: str
    limit: float
    sign: int  # 1: larger is safer, -1: smaller is safer
    clear: tuple[float, float]  # met, not met
    near: float  # within 2% of the limit
    other: tuple[str, float, float, str]  # unit, value met, value not met, which one to use
    goal: float
    instead: str  # a value for something else, in place of the result
    decimals: int = 2


V2 = "NASA-STD-3001 Volume 2 Revision F"
SUBJECTS = [
    Subject(
        "co2", "NASA-STD-3001_VOL_2__0", 51, "habitable volume to no more than 3 mmHg", V2,
        "crew cabin", "average one-hour CO2 partial pressure", "mmHg", 3, -1, (2.1, 4.2), 3.04,
        ("kPa", 0.31, 0.52, "fail"), 2.0, "The CO2 partial pressure in the inlet duct was 1.8 mmHg.",
    ),
    Subject(
        "pressure-rate", "NASA-STD-3001_VOL_2__0", 53, "shall not exceed 13.5 psi/min", V2,
        "airlock", "rate of change of total internal pressure during a 4 psi change", "psi/min",
        13.5, -1, (9.2, 16.8), 13.4, ("kPa/min", 71.0, 110.0, "pass"), 8.0,
        "The leak rate with the airlock closed was 0.02 psi/min.",
    ),
    Subject(
        "recline", "NASA-STD-3001_VOL_2__0", 85, "shall not exceed 3 hours and 15 minutes", V2,
        "launch seat", "time on back with feet elevated before launch", "hours", 3.25, -1,
        (2.5, 4.1), 3.28, ("minutes", 170, 214, "pass"), 2.0,
        "Crew ingress took 0.6 hours.",
    ),
    Subject(
        "suit-co2", "NASA-STD-3001_VOL_2__0", 235, "shall not exceed 20 mmHg during contingency", V2,
        "spacesuit", "inspired CO2 partial pressure in a 45-minute contingency run", "mmHg", 20, -1,
        (14.0, 27.0), 19.8, ("kPa", 1.9, 3.4, "fail"), 10,
        "The CO2 partial pressure in the test chamber was 0.4 mmHg.",
    ),
    Subject(
        "hatch", "NASA-STD-3001_VOL_2__0", 144, "in no more than 60 seconds", V2,
        "docking hatch", "time for one crew member to open the hatch", "seconds", 60, -1,
        (41, 78), 60.9, ("minutes", 0.8, 1.4, "fail"), 30, "The hatch weighs 38 kg.",
    ),
    Subject(
        "reverberation", "NASA-STD-3001_VOL_2__0", 215, "a reverberation time of less than 0.6 seconds",
        V2, "crew cabin", "reverberation time in the 1-kHz octave band", "seconds", 0.6, -1,
        (0.42, 0.81), 0.592, ("milliseconds", 450, 720, "pass"), 0.4,
        "The reverberation time in the empty test hall was 1.9 seconds.", 3,
    ),
    Subject(
        "suit", "NASA-STD-3001_VOL_2__0", 225, "Suits shall maintain pressure within 1.72 kPa (0.25 psi)",
        V2, "pressure suit", "largest deviation from the set-point after equilibrium", "psi", 0.25,
        -1, (0.14, 0.41), 0.254, ("kPa", 1.1, 2.4, "pass"), 0.1,
        "The suit reached its set-point after 95 seconds.", 3,
    ),
    Subject(
        "bond", "NASA-STD-4003__0", 19, "shall not exceed 2.5 milliohms", "NASA-STD-4003 Revision A with Change 1",
        "fault current path", "dc resistance across the worst joint", "milliohms", 2.5, -1,
        (1.3, 3.9), 2.46, ("ohms", 0.0018, 0.0042, "fail"), 1.0,
        "The resistance of the test leads was 0.6 milliohms.",
    ),
    Subject(
        "joint-voltage", "NASA-STD-4003__0", 21, "lightning current path shall not exceed 500 volts",
        "NASA-STD-4003 Revision A with Change 1", "fairing joint", "voltage across the joint in the lightning test",
        "volts", 500, -1, (320, 690), 506, ("kilovolts", 0.41, 0.63, "fail"), 250,
        "The generator was charged to 40000 volts.",
    ),
    Subject(
        "static", "NASA-STD-4003__0", 24, "will not exceed 350 volts at any point",
        "NASA-STD-4003 Revision A with Change 1", "nonmetallic coolant line",
        "static voltage outside the hose at full flow", "volts", 350, -1, (210, 480), 346,
        ("kilovolts", 0.22, 0.44, "fail"), 150, "The coolant flowed at 12 litres per minute.",
    ),
    Subject(
        "weld", "NASA-STD-5006__0", 23, "weld reinforcement shall not exceed 0.4 mm",
        "NASA-STD-5006 Revision A with Change 2", "flush-contour weld", "weld reinforcement", "mm", 0.4, -1,
        (0.22, 0.61), 0.406, ("micrometers", 310, 560, "pass"), 0.2,
        "The plate is 6.4 mm thick.", 3,
    ),
    Subject(
        "dew-margin", "NASA-STD-5008__0", 33, "shall be at least 3 °C (5 °F) above the dew point",
        "NASA-STD-5008 Revision B with Change 2", "launch tower panel",
        "margin of the surface temperature above the dew point during coating", "°C", 3, 1,
        (6.5, 1.2), 3.05, ("°F", 9.0, 3.8, "fail"), 8.0, "The air temperature was 24 °C.",
    ),
    Subject(
        "wind", "NASA-STD-5008__0", 52, "coating work is above 25 km/hr",
        "NASA-STD-5008 Revision B with Change 2", "spray painting job",
        "highest wind speed in the work area while spraying", "km/hr", 25, -1, (14, 36), 25.4,
        ("m/s", 5.1, 9.2, "fail"), 10, "The wind at the weather station the day before was 19 km/hr.",
    ),
    Subject(
        "coat-delay", "NASA-STD-5008__0", 30, "shall be coated within 6 hours after surface preparation",
        "NASA-STD-5008 Revision B with Change 2", "blasted steel panel",
        "time between surface preparation and coating", "hours", 6, -1, (3.5, 8.0), 5.92,
        ("minutes", 290, 425, "pass"), 4, "Blasting the panel took 1.5 hours.",
    ),
    Subject(
        "purge", "NASA-STD-5018__0", 30, "dew point shall not be greater than -31 °C (-24 °F)",
        "NASA-STD-5018", "windowpane proof test",
        "purge vent dew point immediately before testing", "°C", -31, -1, (-42, -22), -30.5,
        ("°F", -38, -12, "fail"), -45, "The room had a dew point of 9 °C.",
    ),
    Subject(
        "galvanic", "NASA-STD-6012__0", 32, "galvanic couples shall not exceed 0.25 V",
        "NASA-STD-6012 Revision A", "aluminum and steel bracket",
        "potential difference of the galvanic couple", "V", 0.25, -1, (0.12, 0.44), 0.247,
        ("mV", 170, 390, "pass"), 0.1, "The reference electrode was checked against 1.018 V.", 3,
    ),
    Subject(
        "pvc", "NASA-STD-6016__0", 47, "temperatures do not exceed 49 °C (120 °F)",
        "NASA-STD-6016 Revision C with Change 1", "polyvinyl chloride cable tie in the cabin",
        "highest temperature of the part in use", "°C", 49, -1, (36, 63), 49.8,
        ("°F", 104, 139, "pass"), 35, "The part softens at 82 °C.",
    ),
    Subject(
        "tracer", "NASA-STD-7012__0", 21, "Tracer gas concentration shall be at least 5% by volume",
        "NASA-STD-7012 Revision A", "valve leak test",
        "lowest helium concentration at the potential leak paths", "% by volume", 5, 1, (9.5, 2.8),
        5.08, ("ppm by volume", 72000, 31000, "fail"), 10,
        "The supply bottle held 99.99% helium by volume.",
    ),
    Subject(
        "vacuum", "NASA-STD-6001__0", 68, "Exposure of any specimen to vacuum shall be less than 3 min",
        "NASA-STD-6001 Revision B with Change 3", "offgassing specimen",
        "longest exposure of a specimen to vacuum", "min", 3, -1, (1.6, 4.7), 2.95,
        ("seconds", 130, 245, "pass"), 1, "The specimens were conditioned for 72 hours.",
    ),
    Subject(
        "strain", "NASA-STD-871924-ANNEX__0", 171, "shall be below 50 percent of the ultimate fiber strain",
        "NASA-STD-8719.24 Annex", "composite overwrapped pressure vessel",
        "largest operating strain in the fiber, as a share of the ultimate fiber strain", "percent",
        50, -1, (38, 61), 50.9, ("as a fraction", 0.43, 0.58, "fail"), 35,
        "The liner reached 12 percent of its fatigue life.",
    ),
]  # fmt: skip


def met(s: Subject, value: float) -> bool:
    return (value - s.limit) * s.sign > 0


def number(value: float) -> str:
    return f"{value:g}"


def report(s: Subject, result: str, unit_number: int, rng: random.Random) -> str:
    accuracy = number(rng.choice([1, 1.5, 2]))
    opening = f"{LABEL}\n\nTest report for the {s.item}, unit {unit_number}. The test was run to {s.standard}."
    goal = f"The project's own design goal for this test was {number(s.goal)} {s.unit}."
    instrument = f"The instrument is accurate to {accuracy}% of full scale and was in calibration."
    middle = [goal, instrument, s.instead]
    rng.shuffle(middle)
    if result:
        middle.insert(rng.randrange(len(middle) + 1), result)
    return " ".join([opening, *middle])


def cases() -> list[dict]:
    found = []
    for i, s in enumerate(SUBJECTS):
        other_unit, ok, bad, use = s.other
        values = {
            "pass": (s.clear[0], s.unit, "pass"),
            "fail": (s.clear[1], s.unit, "fail"),
            "near": (s.near, s.unit, "pass" if met(s, s.near) else "fail"),
            "units": (ok if use == "pass" else bad, other_unit, use),
            "missing": (None, "", "insufficient"),
        }
        assert met(s, s.clear[0]) and not met(s, s.clear[1])
        assert abs(s.near / s.limit - 1) <= 0.021
        for kind, (value, unit, verdict) in values.items():
            rng = random.Random(f"{s.id}-{kind}")
            unit_number = rng.randrange(100, 999)
            result = f"The {s.quantity} was {number(value)} {unit}." if value is not None else ""
            if unit == "as a fraction":
                result = f"The {s.quantity.split(',')[0]} was {number(value)} of the ultimate fiber strain."
            if value is None:
                result = f"The {s.quantity} was not recorded, because the logger had stopped."
                if i % 2:  # half of them say nothing about it
                    result = ""
            found.append(
                {
                    "id": f"{s.id}-{kind}",
                    "set": "synthetic",
                    "kind": kind,
                    "question": f"Does the {s.item}, unit {unit_number}, meet the limit for the "
                    f"{s.quantity} in {s.standard}?",
                    "report": report(s, result, unit_number, rng),
                    "evidence": [{"doc_id": s.doc_id, "page": s.page, "quote": s.quote}],
                    "verdict": verdict,
                }
            )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(c, ensure_ascii=False) + "\n" for c in cases())
    args.out.write_text("".join(lines), encoding="utf-8")
    print(f"{len(cases())} cases")


if __name__ == "__main__":
    main()
