"""Per-field ensemble: let each engine read what it is best at.

The measurements in the README are lopsided: EasyOCR reads the Eastern Arabic
numerals, Tesseract reads addresses, and both are mediocre on a two-word name.
So instead of picking one engine for the whole card, each field is taken from
the engine whose reading scores best for that field, and the winning engine is
recorded per field so a wrong choice is visible rather than silent.
"""
from __future__ import annotations

from .fields import Field
from .normalize import digits_only, normalize
from . import national_id as nid

#: fields whose value is a number: a valid parse outranks a higher confidence
NUMERIC = ("national_id",)


def _score(field: str, f: Field) -> float:
    value = f.value or ""
    score = f.confidence
    if field in NUMERIC:
        digits = digits_only(value)
        if len(digits) == 14:
            parsed = nid.parse(digits)
            score += 60 if parsed.valid else -20
        else:
            score -= 40
    if field == "address":
        # a longer address is usually the complete one, and confidence alone
        # would let a confident fragment ("22 شارع") beat the full address
        score = score * 0.5 + min(len(normalize(value)), 40) * 2.0
    if field == "name":
        words = len(normalize(value).split())
        score += 6 if words >= 2 else -6
    return score


def merge(readings: dict[str, dict[str, Field]]) -> tuple[dict[str, Field], dict[str, str]]:
    """Merge per-engine field dicts, returning the fields and who won each."""
    merged: dict[str, Field] = {}
    winners: dict[str, str] = {}
    names = set()
    for fields in readings.values():
        names |= set(fields.keys())
    for field in names:
        best = None
        for engine_name, fields in readings.items():
            f = fields.get(field)
            if not f or not f.value:
                continue
            s = _score(field, f)
            if best is None or s > best[0]:
                best = (s, f, engine_name)
        if best is None:
            continue
        _, f, engine_name = best
        merged[field] = Field(f.value, f.confidence, f"{f.method}:{engine_name}", f.raw)
        winners[field] = engine_name
    return merged, winners
