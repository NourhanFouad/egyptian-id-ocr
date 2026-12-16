"""Field extraction from OCR lines.

The parser is label-anchored: each field is printed next to an Arabic label,
so the value is whatever the card puts beside that label. Engines disagree
about how to cut a row into boxes, so lines are first clustered into rows and
each row is ordered right to left, which is how Arabic reads. A value that
starts on one box and continues in another box of the same row therefore
arrives as one string, and a value that wrapped onto the next row is picked up
by the fallback.

The national ID number also gets a layout-free pass: a bare 14-digit run
anywhere on the card is accepted, because that field is the one worth
recovering even when the layout is broken.

Confidence is the mean line confidence of the lines the value came from,
reduced when the association is the parser's inference (a neighbouring row)
rather than the engine's own grouping.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Optional

from .engines import Line
from .normalize import digits_only, normalize, repair_text

#: label spellings that appear on cards, and the field each one fills
LABELS: dict[str, tuple[str, ...]] = {
    "name": ("الاسم", "الاسم بالكامل", "اسم"),
    "national_id": ("الرقم القومي", "الرقم القومى", "رقم قومي"),
    "address": ("العنوان بالتفصيل", "العنوان", "محل الاقامة", "محل الإقامة"),
    "birth_place": ("محل الميلاد",),
    "marital_status": ("الحالة الاجتماعية", "الحالة الإجتماعية"),
    "religion": ("الديانة", "الديانه"),
    "profession": ("الوظيفة", "الوظيفه", "المهنة"),
    "issue_office": ("جهة الاصدار", "جهة الإصدار"),
}

#: fields a side must yield before the read counts as complete
REQUIRED = {
    "front": ("name", "address", "national_id"),
    "back": ("marital_status", "religion", "profession"),
    "auto": ("national_id",),
}

#: labels that only appear on the back of a card
BACK_MARKERS = ("الحالة الاجتماعية", "الديانة", "الوظيفة", "جهة الاصدار")

_SPLIT_PUNCT = ":.|،-–—_/\\"


@dataclass
class Field:
    value: Optional[str] = None
    confidence: float = 0.0
    method: str = "none"          # label-inline | label-next-row | regex | derived
    raw: Optional[str] = None

    def as_dict(self) -> dict:
        return {"value": self.value, "confidence": round(self.confidence, 1),
                "method": self.method, "raw": self.raw}


@dataclass
class Row:
    cy: float
    lines: list[Line] = field(default_factory=list)

    @property
    def conf(self) -> float:
        return statistics.fmean(l.conf for l in self.lines) if self.lines else 0.0

    @property
    def text(self) -> str:
        # lines are already ordered right to left
        return " ".join(l.text.strip() for l in self.lines if l.text.strip())


def cluster_rows(lines: list[Line], tol_factor: float = 0.65) -> list[Row]:
    """Group lines into rows by vertical centre, ordered top to bottom.

    Each row's lines are ordered right to left, the reading order of Arabic.
    """
    if not lines:
        return []
    med_h = statistics.median([l.box[3] for l in lines]) or 20.0
    tol = max(med_h * tol_factor, 8.0)
    rows: list[Row] = []
    for line in sorted(lines, key=lambda l: l.box[1] + l.box[3] / 2):
        cy = line.box[1] + line.box[3] / 2
        for row in rows:
            if abs(row.cy - cy) <= tol:
                row.lines.append(line)
                row.cy = statistics.fmean([l.box[1] + l.box[3] / 2 for l in row.lines])
                break
        else:
            rows.append(Row(cy, [line]))
    for row in rows:
        row.lines.sort(key=lambda l: -l.box[0])
    rows.sort(key=lambda r: r.cy)
    return rows


def guess_side(lines: list[Line]) -> str:
    """``front`` or ``back`` from which labels the card carries."""
    text = normalize(" ".join(l.text for l in lines))
    hits = sum(1 for m in BACK_MARKERS if normalize(m) in text)
    return "back" if hits >= 2 else "front"


def _trim(text: str) -> str:
    return (text or "").strip().strip(_SPLIT_PUNCT).strip()


def _find_label(text: str, labels: tuple[str, ...]) -> Optional[tuple[str, str]]:
    """Return ``(label, remainder)`` for the first label found in ``text``."""
    for label in labels:
        idx = text.find(label)
        if idx >= 0:
            return label, text[idx + len(label):]
        norm = normalize(text)
        nlabel = normalize(label)
        if nlabel and nlabel in norm:
            # the engine dropped a hamza or a space: fall back to the folded form
            cut = norm.index(nlabel) + len(nlabel)
            return label, norm[cut:]
    return None


def extract_fields(lines: list[Line], side: str = "auto") -> dict[str, Field]:
    """Map every label found on the card to the value beside it."""
    out: dict[str, Field] = {}
    rows = cluster_rows(lines)
    if not rows:
        return out

    for fname, labels in LABELS.items():
        for i, row in enumerate(rows):
            hit = _find_label(row.text, labels)
            if not hit:
                continue
            _, remainder = hit
            value = _trim(repair_text(remainder))
            if len(normalize(value)) >= 2 and not _looks_like_another_label(value):
                out[fname] = Field(value, row.conf, "label-inline", row.text)
                break
            if i + 1 < len(rows):
                nxt = rows[i + 1]
                value = _trim(repair_text(nxt.text))
                if len(normalize(value)) >= 2 and not _looks_like_another_label(value):
                    out[fname] = Field(value, nxt.conf * 0.75, "label-next-row", row.text)
                    break

    # the national ID also gets a layout-free pass
    current = out.get("national_id")
    if not current or not current.value or len(digits_only(current.value)) != 14:
        for line in lines:
            digits = digits_only(line.text)
            if len(digits) >= 14:
                out["national_id"] = Field(digits[:14], line.conf * 0.9, "regex", line.text)
                break

    if "national_id" in out and out["national_id"].value:
        out["national_id"].value = digits_only(out["national_id"].value)[:14]
    return out


def _looks_like_another_label(text: str) -> bool:
    norm = normalize(text)
    return any(normalize(lab) in norm for labels in LABELS.values() for lab in labels
               if len(normalize(lab)) > 2)


def missing_required(fields: dict[str, Field], side: str = "auto") -> list[str]:
    need = REQUIRED.get(side, REQUIRED["auto"])
    return [f for f in need if not (fields.get(f) and fields[f].value)]
