"""Measure OCR strategies on the labelled sample set.

Fairness rules:

* every strategy reads the *same* crop: the card is detected, warped and
  squared up once per image, and that identical array goes to each strategy;
* each strategy is a fixed recipe (no per-image retries, no per-engine tuning
  beyond the settings in ``egyptian_id_ocr``);
* only the fields that side of the card actually prints are scored, so a back
  card is not penalised for lacking a name;
* a field counts as correct only on an exact match after Arabic normalisation
  (alef/yeh folding, ta marbuta folding, numeral conversion);
* speed is wall-clock OCR time per image, reported as a median.

Per-image records are appended to ``benchmarks/raw/<strategy>.jsonl`` so a long
run resumes where it stopped. ``--summarize`` turns the records into
``benchmarks/results.json``.

Usage::

    python scripts/benchmark.py --strategies tesseract easyocr easyocr+refine ensemble --cards 2
    python scripts/benchmark.py --summarize
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egyptian_id_ocr import national_id as nid  # noqa: E402
from egyptian_id_ocr.detect import detect_and_warp  # noqa: E402
from egyptian_id_ocr.engines import EasyOCREngine, PaddleOCREngine, TesseractEngine  # noqa: E402
from egyptian_id_ocr.ensemble import merge as merge_fields  # noqa: E402
from egyptian_id_ocr.fields import extract_fields, guess_side  # noqa: E402
from egyptian_id_ocr.normalize import normalize  # noqa: E402
from egyptian_id_ocr.refine import best_14, refine_fields  # noqa: E402

ROT_FIX = {"rotate90": cv2.ROTATE_90_COUNTERCLOCKWISE, "rotate180": cv2.ROTATE_180,
           "rotate270": cv2.ROTATE_90_CLOCKWISE}

#: what each side of the card actually prints (derived fields included)
SIDE_FIELDS = {
    "front": ("name", "address", "national_id", "birth_date", "governorate", "gender"),
    "back": ("address", "marital_status", "religion", "profession"),
}


class _Val:
    def __init__(self, value):
        self.value = value


def load_labels(sample_dir: Path) -> list[dict]:
    return json.loads((sample_dir / "labels.json").read_text(encoding="utf-8"))


def prepare(sample_dir: Path, entry: dict) -> np.ndarray | None:
    img = cv2.imread(str(sample_dir / entry["image"]), cv2.IMREAD_COLOR)
    if img is None:
        return None
    fix = ROT_FIX.get(entry["augmentation"])
    if fix is not None:
        img = cv2.rotate(img, fix)
    warped, _, _ = detect_and_warp(img)
    return warped


def truth_for(entry: dict) -> dict:
    truth = dict(entry["fields"])
    if truth.get("national_id"):
        parsed = nid.parse(truth["national_id"])
        truth["birth_date"] = parsed.birth_date.isoformat() if parsed.birth_date else None
        truth["governorate"] = parsed.governorate_ar
        truth["gender"] = parsed.gender
    return {k: v for k, v in truth.items() if k in SIDE_FIELDS[entry["side"]]}


class Strategy:
    """A named recipe over one shared crop."""

    def __init__(self, name: str, tessdata: str | None):
        self.name = name
        self.tessdata = tessdata
        self._cache: dict[str, object] = {}

    def engine(self, key: str):
        if key not in self._cache:
            self._cache[key] = {
                "easyocr": EasyOCREngine,
                "tesseract": lambda: TesseractEngine(tessdata_dir=self.tessdata),
                "paddle": PaddleOCREngine,
            }[key]()
        return self._cache[key]

    def fields(self, image: np.ndarray) -> dict:
        name = self.name
        if name == "ensemble":
            easy = self.engine("easyocr")
            le = easy.ocr(image)
            fe = extract_fields(le, guess_side(le))
            fe = refine_fields(image, le, fe, easy)
            tess = self.engine("tesseract")
            lt = tess.ocr(image)
            ft = extract_fields(lt, guess_side(lt))
            merged, _ = merge_fields({"easyocr": fe, "tesseract": ft})
            return merged

        base = name.split("+")[0]
        engine = self.engine(base)
        lines = engine.ocr(image)
        fields = extract_fields(lines, guess_side(lines))
        if "refine" in name:
            fields = refine_fields(image, lines, fields, engine)
        return fields


def score(fields: dict, truth: dict) -> dict[str, bool]:
    out = {}
    for key, want in truth.items():
        if want in (None, ""):
            continue
        got = fields.get(key)
        value = got.value if hasattr(got, "value") else got
        if value in (None, ""):
            out[key] = False
        elif key == "national_id":
            out[key] = normalize(value) == normalize(want)
        elif key == "gender":
            out[key] = str(value).strip().lower() == str(want).strip().lower()
        else:
            out[key] = (normalize(value, fold_ta_marbuta=True)
                        == normalize(want, fold_ta_marbuta=True))
    return out


def run_strategy(name: str, cards: list[tuple[dict, np.ndarray]], tessdata: str | None,
                 raw_path: Path) -> None:
    strategy = Strategy(name, tessdata)
    base = name.split("+")[0]
    if base != "ensemble":
        ok, why = strategy.engine(base).available()
        if not ok:
            raw_path.write_text(json.dumps({"strategy": name, "available": False, "reason": why}) + "\n",
                                encoding="utf-8")
            print(f"{name}: unavailable ({why})")
            return

    done = set()
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "image" in rec:
                done.add(rec["image"])

    with raw_path.open("a", encoding="utf-8") as fh:
        for entry, image in cards:
            if entry["image"] in done:
                continue
            t0 = time.perf_counter()
            try:
                fields = strategy.fields(image)
                error = None
            except Exception as exc:
                fields, error = {}, str(exc)
            seconds = time.perf_counter() - t0
            parsed = nid.parse(fields["national_id"].value) if fields.get("national_id") else None
            if parsed and parsed.valid:
                fields["birth_date"] = _Val(parsed.birth_date.isoformat())
                fields["governorate"] = _Val(parsed.governorate_ar)
                fields["gender"] = _Val(parsed.gender)
            scored = score(fields, truth_for(entry))
            fh.write(json.dumps({"image": entry["image"], "side": entry["side"],
                                 "augmentation": entry["augmentation"],
                                 "seconds": round(seconds, 2), "scored": scored,
                                 "error": error}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  {name:16s} {entry['image']:26s} {seconds:5.1f}s  "
                  f"{sum(scored.values())}/{len(scored)}", flush=True)


def summarize(raw_dir: Path, out: Path) -> dict:
    results = {"engines": []}
    for path in sorted(raw_dir.glob("*.jsonl")):
        records, unavailable = [], None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("available") is False:
                unavailable = rec.get("reason")
                continue
            if "scored" in rec:
                records.append(rec)
        name = path.stem
        if unavailable and not records:
            results["engines"].append({"engine": name, "available": False, "reason": unavailable})
            continue
        if not records:
            continue
        per_field: dict[str, list[bool]] = {}
        by_aug: dict[str, list[bool]] = {}
        for rec in records:
            for key, good in rec["scored"].items():
                per_field.setdefault(key, []).append(good)
                by_aug.setdefault(rec["augmentation"], []).append(good)
        times = [rec["seconds"] for rec in records]
        all_vals = [v for vals in per_field.values() for v in vals]
        results["engines"].append({
            "engine": name, "available": True, "images": len(records),
            "fields": {k: {"accuracy": round(100.0 * sum(v) / len(v), 1), "n": len(v)}
                       for k, v in per_field.items()},
            "by_augmentation": {k: {"accuracy": round(100.0 * sum(v) / len(v), 1), "n": len(v)}
                                for k, v in sorted(by_aug.items())},
            "overall_accuracy": round(100.0 * sum(all_vals) / len(all_vals), 1),
            "seconds_per_image": {"median": round(statistics.median(times), 2),
                                  "mean": round(statistics.fmean(times), 2),
                                  "max": round(max(times), 2)},
        })
    results["engines"].sort(key=lambda r: -(r.get("overall_accuracy") or -1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+",
                    default=["tesseract", "easyocr", "paddle", "easyocr+refine", "ensemble"])
    ap.add_argument("--engines", nargs="+", default=None, help="alias for --strategies")
    ap.add_argument("--samples", default=str(ROOT / "data" / "samples"))
    ap.add_argument("--tessdata", default=str(ROOT / "tessdata"))
    ap.add_argument("--augs", nargs="+", default=[], help="only these augmentations")
    ap.add_argument("--cards", type=int, default=0, help="only cards 0..N-1 of each side")
    ap.add_argument("--raw-dir", default=str(ROOT / "benchmarks" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    strategies = args.engines or args.strategies

    if not args.summarize:
        sample_dir = Path(args.samples)
        entries = load_labels(sample_dir)
        if args.augs:
            entries = [e for e in entries if e["augmentation"] in args.augs]
        if args.cards:
            entries = [e for e in entries if int(e["image"].split("_")[1]) < args.cards]
        cards = []
        for entry in entries:
            image = prepare(sample_dir, entry)
            if image is not None:
                cards.append((entry, image))
        print(f"prepared {len(cards)} cards", flush=True)
        for name in strategies:
            print(f"running {name} ...", flush=True)
            run_strategy(name, cards, args.tessdata, raw_dir / f"{name}.jsonl")

    results = summarize(raw_dir, Path(args.out))
    print(f"\nwrote {args.out}")
    for r in results["engines"]:
        if not r["available"]:
            print(f"{r['engine']:16s} unavailable: {r['reason']}")
            continue
        print(f"{r['engine']:16s} overall {r['overall_accuracy']:5.1f}%  "
              f"median {r['seconds_per_image']['median']}s/img  (n={r['images']})")
        for k, v in r["fields"].items():
            print(f"    {k:15s} {v['accuracy']:5.1f}%  (n={v['n']})")


if __name__ == "__main__":
    main()
