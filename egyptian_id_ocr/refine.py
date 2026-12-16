"""Field-level re-reading: crop one value, blow it up, read it alone.

Whole-card OCR asks one engine to segment a layout, find text and recognise it
in one pass, and a single bad segmentation costs a whole field. The refine pass
puts that back together: the label-anchored parser already knows where each
value sits, so the value's own box is cropped, upscaled, and read on its own.
Small text (a 14-digit number printed at 32 px) gains the most.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

import cv2
import numpy as np

from .engines import Engine, Line
from .fields import LABELS, Field, cluster_rows, extract_fields
from .normalize import digits_only, normalize, repair_text
from . import national_id as nid


def _label_row(rows, labels) -> Optional[int]:
    for i, row in enumerate(rows):
        text = row.text
        for label in labels:
            if label in text or normalize(label) in normalize(text):
                return i
    return None


def row_box(lines: list[Line], field: str, pad_ratio: float = 0.3) -> Optional[tuple[int, int, int, int]]:
    """Bounding box of the row that carries ``field``'s label.

    Cropping the whole row (label included) rather than just the value keeps
    this robust: engines disagree about where the label ends and the value
    begins, sometimes returning them as one box. The crop is then re-parsed
    with the same label logic, so it does not matter.
    """
    rows = cluster_rows(lines)
    idx = _label_row(rows, LABELS[field])
    if idx is None:
        return None
    row = rows[idx]
    x0 = min(l.box[0] for l in row.lines)
    y0 = min(l.box[1] for l in row.lines)
    x1 = max(l.box[0] + l.box[2] for l in row.lines)
    y1 = max(l.box[1] + l.box[3] for l in row.lines)
    pad = int(max((y1 - y0) * pad_ratio, 6))
    return (max(int(x0) - pad, 0), max(int(y0) - pad, 0),
            int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad)


def read_crop(engine: Engine, crop: np.ndarray, scale: float = 3.0) -> list[Line]:
    """OCR one crop, upscaled and binarised, keeping the variant with most text."""
    if crop.size == 0:
        return []
    big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 7, 7, 21)
    sharp = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    best: list[Line] = []
    best_len = -1
    for img in (sharp, otsu):
        try:
            lines = engine.ocr(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        except Exception:
            continue
        length = sum(len(normalize(l.text)) for l in lines)
        if length > best_len:
            best, best_len = lines, length
    return best


def needs_refine(field: str, f: Field) -> bool:
    """Re-read only where it can pay: missing, short, low confidence, invalid."""
    value = f.value or ""
    if not value or len(normalize(value)) < 3:
        return True
    if f.confidence < 60:
        return True
    if field == "national_id":
        digits = digits_only(value)
        return len(digits) != 14 or not nid.parse(digits).valid
    if field == "name":
        return len(normalize(value).split()) < 2
    return False


def refine_fields(warped: np.ndarray, lines: list[Line], fields: dict[str, Field],
                  engine: Engine, force: bool = False) -> dict[str, Field]:
    """Re-read the fields that look weak from their own upscaled row crop."""
    out = dict(fields)
    for name in list(out.keys()):
        if name in ("birth_date", "governorate", "gender") or name not in LABELS:
            continue
        if not force and not needs_refine(name, out[name]):
            continue
        box = row_box(lines, name)
        if box is None:
            continue
        x, y, w, h = box
        crop_lines = read_crop(engine, warped[y:y + h, x:x + w])
        if not crop_lines:
            continue
        sub = extract_fields(crop_lines, "auto")
        candidate = sub.get(name)
        if not candidate or not candidate.value:
            continue
        current = out[name]
        cur_len = len(normalize(current.value or ""))
        new_len = len(normalize(candidate.value))
        if new_len > cur_len or (new_len == cur_len and candidate.confidence > current.confidence + 10):
            out[name] = Field(repair_text(candidate.value), candidate.confidence, "refined-crop", current.raw)
    return out


def best_14(digits: str) -> tuple[Optional[str], bool]:
    """Return a structurally valid 14-digit number, repairing one typo if needed.

    Only single-character insertions or deletions that produce a number passing
    the date and governorate checks are accepted, and the caller is told that a
    repair happened. Anything else stays as the engine read it, so the failure
    surfaces instead of being hidden.
    """
    digits = digits_only(digits)
    if not digits:
        return None, False
    if len(digits) == 14 and nid.parse(digits).valid:
        return digits, False
    if len(digits) in (13, 15):
        candidates = []
        if len(digits) == 13:
            for pos in range(14):
                for d in "0123456789":
                    candidates.append(digits[:pos] + d + digits[pos:])
        else:
            candidates = [digits[:i] + digits[i + 1:] for i in range(len(digits))]
        for cand in candidates:
            if nid.parse(cand).valid:
                return cand, True
    return (digits if len(digits) == 14 else None), False
