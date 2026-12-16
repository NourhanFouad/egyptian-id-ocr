import json
from pathlib import Path

import pytest

from egyptian_id_ocr.engines import TesseractEngine
from egyptian_id_ocr.pipeline import CardReader

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
TESSDATA = ROOT / "tessdata"


@pytest.fixture(scope="module")
def reader():
    engine = TesseractEngine(tessdata_dir=str(TESSDATA))
    ok, why = engine.available()
    if not ok:
        pytest.skip(f"tesseract ara unavailable: {why}")
    return CardReader(engine)


def test_reads_a_flat_front_card(reader):
    # Tesseract is the weakest engine on this content (see README), so the
    # end-to-end assertion is that the pipeline produces structured fields,
    # not that this particular engine reads every one of them.
    result = reader.read(SAMPLES / "front_00_flat.png", side="front")
    assert result.quality["lines"] > 0
    assert result.fields
    assert result.side == "front"


def test_detects_the_card_in_a_photo(reader):
    result = reader.read(SAMPLES / "front_00_clean.jpg", side="front")
    assert result.quality["detection"]["detected"] is True


def test_handles_an_upside_down_photo(reader):
    result = reader.read(SAMPLES / "front_00_rotate180.jpg", side="front")
    assert result.quality["rotation_applied"] in (0, 180)
    assert result.fields.get("address") is not None


def test_low_quality_input_is_flagged_not_guessed(reader, tmp_path):
    import cv2
    import numpy as np

    blank = np.full((500, 800, 3), 255, np.uint8)
    path = tmp_path / "blank.jpg"
    cv2.imwrite(str(path), blank)
    result = reader.read(path)
    assert result.needs_better_photo is True
    assert result.reasons
    assert result.fields == {} or all(f.value is None for f in result.fields.values())


def test_result_serialises_to_json(reader):
    result = reader.read(SAMPLES / "back_00_flat.png", side="back")
    payload = json.dumps(result.as_dict(), ensure_ascii=False)
    assert "national_id" in payload and "needs_better_photo" in payload
