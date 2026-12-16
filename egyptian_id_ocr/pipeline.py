"""The whole read: photo in, structured card out.

Order of operations matters for speed and for honesty:

1. detect the card and perspective-correct it;
2. pick the orientation by trying 0/90/180/270 on one cheap variant and
   scoring the text that comes back (an upside-down photo is common);
3. re-read the winning orientation with the remaining preprocessing variants
   and keep the best result;
4. parse fields, validate the national ID, derive birth date, governorate and
   sex, and decide whether the photo is good enough to trust at all.

Nothing is guessed: a field the parser did not find stays ``None`` and the
result carries a ``needs_better_photo`` flag with the reasons.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from . import national_id as nid
from .detect import detect_and_warp, rotations, warp_card
from .engines import Engine, HybridEngine, Line, TesseractEngine
from .ensemble import merge as merge_fields
from .fields import Field, extract_fields, guess_side, missing_required
from .refine import best_14, refine_fields
from .normalize import digits_only, normalize

#: below this mean line confidence the photo is called too poor to trust
MIN_MEAN_CONF = 55.0
#: below this per-field confidence the value is kept but flagged
MIN_FIELD_CONF = 50.0


@dataclass
class CardResult:
    side: str = "auto"
    engine: str = ""
    fields: dict[str, Field] = field(default_factory=dict)
    national_id: dict[str, Any] = field(default_factory=dict)
    needs_better_photo: bool = False
    reasons: list[str] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    debug: dict[str, Any] = field(default_factory=dict)
    lines: list[Line] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "side": self.side,
            "engine": self.engine,
            "fields": {k: v.as_dict() for k, v in self.fields.items()},
            "national_id": self.national_id,
            "needs_better_photo": self.needs_better_photo,
            "reasons": self.reasons,
            "quality": self.quality,
        }


def _score(lines: list[Line]) -> float:
    """How much trustworthy Arabic text a candidate rotation produced."""
    if not lines:
        return 0.0
    total = 0.0
    for line in lines:
        arabic = sum(1 for ch in line.text if "\u0600" <= ch <= "\u06FF")
        digits = sum(1 for ch in line.text if ch.isdigit())
        weight = min(len(line.text), 40) / 40.0
        total += line.conf * weight * (1.0 + 0.15 * min(arabic + digits, 10))
    return total


class CardReader:
    """Read one card image with one engine (or a hybrid of several)."""

    def __init__(self, engine: Optional[Engine] = None, try_rotations: bool = True,
                 variants: Optional[tuple[str, ...]] = None, refine: bool = False,
                 probe_engine: Optional[Engine] = None):
        self.engine = engine or TesseractEngine()
        self.try_rotations = try_rotations
        #: extra preprocessing variants to try. Tesseract benefits from a second
        #: pass; the deep-learning engines normalise internally and a second
        #: pass costs seconds, not tenths.
        if variants is None:
            variants = ("clahe", "denoise") if isinstance(self.engine, TesseractEngine) else ("clahe",)
        self.variants = variants
        #: cheap engine used only to decide which way up the card is
        self.probe_engine = probe_engine
        #: re-read every located field from its own upscaled crop
        self.refine = refine

    # -- helpers ---------------------------------------------------------
    def _read_once(self, img: np.ndarray, variant: str,
                   engine: Optional[Engine] = None) -> tuple[list[Line], float]:
        eng = engine or self.engine
        if hasattr(eng, "variant"):
            eng.variant = variant
        t0 = time.perf_counter()
        try:
            lines = eng.ocr(img)
        except Exception as exc:  # an engine that dies should not kill the read
            self._last_error = str(exc)
            lines = []
        return lines, time.perf_counter() - t0

    def _best_rotation(self, warped: np.ndarray) -> tuple[int, np.ndarray, list[Line], float]:
        best = (0, warped, [], -1.0)
        candidates = rotations(warped) if self.try_rotations else [(0, warped)]
        for deg, img in candidates:
            # a smaller image is enough to tell which way up the card is
            probe = cv2.resize(img, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
            lines, _ = self._read_once(probe, self.variants[0], self.probe_engine)
            s = _score(lines)
            if s > best[3]:
                best = (deg, img, lines, s)
        return best

    # -- public ----------------------------------------------------------
    def read(self, image, side: str = "auto", save_debug: Optional[str] = None) -> CardResult:
        t_start = time.perf_counter()
        bgr = _load(image)
        warped, quad, det = detect_and_warp(bgr)

        deg, oriented, lines, _ = self._best_rotation(warped)
        if side == "auto":
            side = guess_side(lines)
        best_fields = extract_fields(lines, side)
        best_lines, best_variant, best_score = lines, self.variants[0], _score(lines)

        for variant in self.variants[1:]:
            lines_v, _ = self._read_once(oriented, variant)
            score_v = _score(lines_v)
            if score_v > best_score:
                best_lines, best_variant, best_score = lines_v, variant, score_v

        fields = extract_fields(best_lines, side)
        if len(fields) > len(best_fields):
            best_fields = fields
        fields = best_fields

        if self.refine:
            fields = refine_fields(oriented, best_lines, fields, self.engine)

        # a single-character typo in the number is worth repairing, but only
        # when the repair passes the date and governorate checks
        if "national_id" in fields and fields["national_id"].value:
            repaired, was_repaired = best_14(fields["national_id"].value)
            if repaired and repaired != fields["national_id"].value:
                fields["national_id"] = Field(repaired, fields["national_id"].confidence,
                                              fields["national_id"].method + "+repaired",
                                              fields["national_id"].raw)

        # national ID: validate whatever the parser found
        id_field = fields.get("national_id")
        parsed = nid.parse(id_field.value or "", verify_checksum=True) if id_field else nid.NationalId(raw="")
        if parsed.valid and parsed.birth_date:
            if parsed.birth_date:
                fields["birth_date"] = Field(parsed.birth_date.isoformat(), 95.0, "derived", parsed.digits)
            if parsed.governorate_ar:
                fields["governorate"] = Field(parsed.governorate_ar, 95.0, "derived", parsed.digits)
            if parsed.gender:
                fields["gender"] = Field(parsed.gender, 95.0, "derived", parsed.digits)

        mean_conf = float(np.mean([l.conf for l in best_lines])) if best_lines else 0.0
        reasons: list[str] = []
        if not det["detected"]:
            reasons.append("card edges not found; OCR ran on the whole photo")
        if not best_lines:
            reasons.append("no text found in the image")
        if mean_conf and mean_conf < MIN_MEAN_CONF:
            reasons.append(f"mean OCR confidence {mean_conf:.0f} is below {MIN_MEAN_CONF:.0f}")
        for name in missing_required(fields, side):
            reasons.append(f"required field {name!r} not found")
        if id_field and not parsed.valid:
            reasons.extend(f"national ID: {r}" for r in parsed.reasons)
        low = [k for k, v in fields.items() if v.method != "derived" and v.confidence < MIN_FIELD_CONF]
        if low:
            reasons.append("low confidence: " + ", ".join(sorted(low)))

        result = CardResult(
            side=side,
            engine=self.engine.name,
            fields=fields,
            national_id=parsed.as_dict(),
            needs_better_photo=bool([r for r in reasons if "low confidence" not in r]),
            reasons=reasons,
            quality={
                "mean_line_conf": round(mean_conf, 1),
                "lines": len(best_lines),
                "rotation_applied": deg,
                "variant": best_variant,
                "detection": det,
                "seconds": round(time.perf_counter() - t_start, 2),
            },
            lines=best_lines,
        )
        if save_debug:
            result.debug = _save_debug(save_debug, bgr, warped, oriented, quad, best_lines)
        return result


class EnsembleReader:
    """Read with several engines and keep the best reading of each field."""

    def __init__(self, engines: list[Engine], try_rotations: bool = True, refine: bool = True):
        # orientation is decided with the fastest member so the slow engine
        # reads once, not four times
        probe = min(engines, key=lambda e: 0 if isinstance(e, TesseractEngine) else 1)
        self.readers = [CardReader(e, try_rotations=try_rotations, refine=refine,
                                   probe_engine=probe) for e in engines]
        self.engine = HybridEngine(engines) if len(engines) > 1 else engines[0]

    def read(self, image, side: str = "auto", save_debug: Optional[str] = None) -> CardResult:
        results = [r.read(image, side=side) for r in self.readers]
        readings = {r.engine: r.fields for r in results}
        merged, winners = merge_fields(readings)
        base = max(results, key=lambda r: len([f for f in r.fields.values() if f.value]))
        base.fields = merged
        base.engine = "ensemble(" + "+".join(r.engine for r in results) + ")"
        base.quality["field_winners"] = winners
        missing = missing_required(merged, base.side)
        reasons = [f"required field {n!r} not found" for n in missing]
        id_field = merged.get("national_id")
        parsed = nid.parse(id_field.value) if id_field and id_field.value else None
        if parsed is not None and not parsed.valid:
            reasons.extend(f"national ID: {r}" for r in parsed.reasons)
        if not any(f.value for f in merged.values()):
            reasons.append("no field was read")
        base.reasons = reasons
        base.needs_better_photo = bool(reasons)
        return base


def _load(image) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    img = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image}")
    return img


def _save_debug(outdir, bgr, warped, oriented, quad, lines) -> dict:
    import os

    os.makedirs(outdir, exist_ok=True)
    paths = {}
    overlay = bgr.copy()
    if quad is not None:
        cv2.polylines(overlay, [quad.astype(int)], True, (0, 255, 0), 3)
    cv2.imwrite(os.path.join(outdir, "01_input_overlay.png"), overlay)
    cv2.imwrite(os.path.join(outdir, "02_warped.png"), warped)
    cv2.imwrite(os.path.join(outdir, "03_oriented.png"), oriented)
    boxes = oriented.copy()
    for line in lines:
        x, y, w, h = [int(v) for v in line.box]
        cv2.rectangle(boxes, (x, y), (x + w, y + h), (0, 200, 0), 2)
    cv2.imwrite(os.path.join(outdir, "04_lines.png"), boxes)
    paths["dir"] = outdir
    return paths
