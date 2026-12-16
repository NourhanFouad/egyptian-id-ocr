"""Command line entry point: ``python -m egyptian_id_ocr.cli card.jpg --json``."""
from __future__ import annotations

import argparse
import json
import sys

from .engines import EasyOCREngine, HybridEngine, PaddleOCREngine, TesseractEngine
from .pipeline import CardReader, EnsembleReader


def build_engine(name: str, tessdata: str | None = None):
    if name == "tesseract":
        return TesseractEngine(tessdata_dir=tessdata)
    if name == "easyocr":
        return EasyOCREngine()
    if name == "paddle":
        return PaddleOCREngine()
    if name == "hybrid":
        members = [TesseractEngine(tessdata_dir=tessdata), EasyOCREngine(), PaddleOCREngine()]
        return HybridEngine(members)
    if name == "ensemble":
        return EnsembleReader([EasyOCREngine(), TesseractEngine(tessdata_dir=tessdata)], refine=True)
    raise SystemExit(f"unknown engine {name!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="egyptian-id-ocr", description="Read an Egyptian ID card photo.")
    ap.add_argument("image", help="path to a photo of the card")
    ap.add_argument("--engine", default="tesseract",
                    choices=["tesseract", "easyocr", "paddle", "hybrid", "ensemble"],
                    help="ensemble = EasyOCR for numbers, Tesseract for addresses, "
                         "confidence-based choice per field (the most accurate)")
    ap.add_argument("--side", default="auto", choices=["auto", "front", "back"])
    ap.add_argument("--tessdata", default=None, help="directory holding ara.traineddata")
    ap.add_argument("--no-rotation", action="store_true", help="skip the 0/90/180/270 search")
    ap.add_argument("--debug-dir", default=None, help="write detection/OCR overlay images here")
    ap.add_argument("--refine", action="store_true", help="re-read weak fields from their own crops")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)

    engine = build_engine(args.engine, args.tessdata)
    if isinstance(engine, EnsembleReader):
        reader = engine
    else:
        ok, why = engine.available()
        if not ok:
            print(f"engine {args.engine} unavailable: {why}", file=sys.stderr)
            return 2
        reader = CardReader(engine, try_rotations=not args.no_rotation, refine=args.refine)
    result = reader.read(args.image, side=args.side, save_debug=args.debug_dir)

    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"engine: {result.engine}   side: {result.side}   "
          f"{result.quality['seconds']}s   rotation: {result.quality['rotation_applied']}")
    for name, f in result.fields.items():
        print(f"  {name:15s} {str(f.value):45s} conf {f.confidence:5.1f}  ({f.method})")
    if result.national_id:
        n = result.national_id
        print(f"  national ID valid: {n['valid']}"
              f"{'' if n['valid'] else '  -> ' + '; '.join(n['reasons'])}")
    if result.needs_better_photo:
        print("needs a better photo: " + "; ".join(result.reasons))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
