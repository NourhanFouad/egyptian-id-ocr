"""OCR engines behind one interface.

Every engine returns the same thing: a list of :class:`Line` with text, a
0-100 confidence and a pixel box. That is what lets the benchmark compare
engines on identical crops and lets the field parser stay engine-agnostic.

Engines are optional. Tesseract needs the ``ara`` traineddata, EasyOCR and
PaddleOCR need their own packages and download model weights on first use.
:meth:`Engine.available` answers without raising so a benchmark can report
"not installed" instead of crashing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Line:
    """One text line as an engine saw it."""

    text: str
    conf: float
    box: tuple[float, float, float, float]  # x, y, w, h

    def as_dict(self) -> dict:
        return {"text": self.text, "conf": round(float(self.conf), 1),
                "box": [round(float(v), 1) for v in self.box]}


def _clean(lines: list[Line]) -> list[Line]:
    out = [l for l in lines if l.text and l.text.strip()]
    out.sort(key=lambda l: (round(l.box[1] / 12.0), l.box[0]))
    return out


class Engine:
    name = "base"

    def available(self) -> tuple[bool, str]:
        return True, "ok"

    def ocr(self, bgr: np.ndarray) -> list[Line]:
        raise NotImplementedError


class TesseractEngine(Engine):
    """Tesseract with the Arabic traineddata (the baseline)."""

    name = "tesseract-ara"

    def __init__(self, lang: str = "ara", psm: int = 6, oem: int = 1,
                 tessdata_dir: Optional[str] = None, variant: str = "clahe",
                 timeout: float = 25.0):
        self.lang = lang
        self.psm = psm
        self.oem = oem
        self.tessdata_dir = tessdata_dir
        self.variant = variant
        #: seconds; Tesseract can spiral on a noisy frame and we would rather
        #: report an empty read than block a whole batch
        self.timeout = timeout

    def _env(self):
        if self.tessdata_dir:
            os.environ["TESSDATA_PREFIX"] = self.tessdata_dir

    def available(self) -> tuple[bool, str]:
        try:
            import pytesseract
        except ImportError:
            return False, "pytesseract not installed"
        self._env()
        try:
            langs = pytesseract.get_languages(config="")
        except Exception as exc:  # tesseract binary missing
            return False, f"tesseract not runnable: {exc}"
        if self.lang not in langs:
            return False, f"traineddata {self.lang!r} missing (have {langs})"
        return True, "ok"

    def ocr(self, bgr: np.ndarray) -> list[Line]:
        import pytesseract
        from pytesseract import Output

        from .preprocess import variants

        self._env()
        img = variants(bgr)[self.variant]
        try:
            data = pytesseract.image_to_data(
                img, lang=self.lang, config=f"--oem {self.oem} --psm {self.psm}",
                output_type=Output.DICT, timeout=self.timeout,
            )
        except RuntimeError:
            # pytesseract raises RuntimeError when the timeout trips
            return []
        rows: dict[tuple[int, int, int], list[int]] = {}
        for i, word in enumerate(data["text"]):
            if not word or not word.strip():
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            rows.setdefault(key, []).append(i)

        lines: list[Line] = []
        for key, idxs in rows.items():
            words = [data["text"][i].strip() for i in idxs]
            confs = [float(data["conf"][i]) for i in idxs if float(data["conf"][i]) >= 0]
            x0 = min(data["left"][i] for i in idxs)
            y0 = min(data["top"][i] for i in idxs)
            x1 = max(data["left"][i] + data["width"][i] for i in idxs)
            y1 = max(data["top"][i] + data["height"][i] for i in idxs)
            lines.append(Line(" ".join(words), float(np.mean(confs)) if confs else 0.0,
                              (x0, y0, x1 - x0, y1 - y0)))
        return _clean(lines)


class EasyOCREngine(Engine):
    """EasyOCR's Arabic recogniser (CRAFT detector + CRNN recogniser)."""

    name = "easyocr-ar"

    def __init__(self, langs=("ar", "en"), gpu: bool = False):
        self.langs = list(langs)
        self.gpu = gpu
        self._reader = None

    def available(self) -> tuple[bool, str]:
        try:
            import easyocr  # noqa: F401
        except Exception as exc:
            return False, f"easyocr not installed: {exc}"
        return True, "ok"

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(self.langs, gpu=self.gpu, verbose=False)
        return self._reader

    def ocr(self, bgr: np.ndarray) -> list[Line]:
        reader = self._get_reader()
        results = reader.readtext(bgr, detail=1, paragraph=False)
        lines = []
        for box, text, conf in results:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            lines.append(Line(text, float(conf) * 100.0,
                              (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))))
        return _clean(lines)


class PaddleOCREngine(Engine):
    """PaddleOCR PP-OCR with the Arabic recognition model.

    PP-OCR's Arabic recogniser returns glyphs in visual order, so each line is
    reversed back into logical order before it leaves the engine. The angle
    classifier is off by default: it costs about a minute per image on CPU
    here (the orientation search in :class:`CardReader` covers rotation).
    """

    name = "paddleocr-ar"

    def __init__(self, lang: str = "ar", use_angle_cls: bool = False):
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._ocr = None

    def available(self) -> tuple[bool, str]:
        try:
            import paddleocr  # noqa: F401
        except Exception as exc:
            return False, f"paddleocr not installed: {exc}"
        return True, "ok"

    def _get(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR
            try:
                self._ocr = PaddleOCR(lang=self.lang, use_angle_cls=self.use_angle_cls, show_log=False)
            except TypeError:  # newer versions dropped show_log
                self._ocr = PaddleOCR(lang=self.lang, use_angle_cls=self.use_angle_cls)
        return self._ocr

    def ocr(self, bgr: np.ndarray) -> list[Line]:
        ocr = self._get()
        try:
            raw = ocr.ocr(bgr, cls=self.use_angle_cls)
        except TypeError:
            raw = ocr.ocr(bgr)
        lines: list[Line] = []
        page = raw[0] if raw and isinstance(raw[0], list) else raw
        for item in page or []:
            if not item or len(item) < 2:
                continue
            box, (text, conf) = item[0], item[1]
            text = text[::-1]
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            lines.append(Line(text, float(conf) * 100.0,
                              (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))))
        return _clean(lines)


class HybridEngine(Engine):
    """Run several engines and keep the best line for each place on the card.

    Lines from different engines rarely align exactly, so they are clustered
    by overlap and the cluster keeps its highest-confidence text. This is the
    cheap version of "confidence-based selection": no extra model, and every
    kept line is still traceable to the engine that produced it.
    """

    name = "hybrid"

    def __init__(self, engines: list[Engine]):
        self.engines = engines
        self.last_sources: dict[str, str] = {}

    def available(self) -> tuple[bool, str]:
        ready = [e for e in self.engines if e.available()[0]]
        if not ready:
            return False, "no member engine available"
        return True, f"{len(ready)}/{len(self.engines)} engines available"

    def ocr(self, bgr: np.ndarray) -> list[Line]:
        gathered: list[tuple[Line, str]] = []
        for eng in self.engines:
            ok, _ = eng.available()
            if not ok:
                continue
            try:
                for line in eng.ocr(bgr):
                    gathered.append((line, eng.name))
            except Exception:
                continue
        kept: list[tuple[Line, str]] = []
        for line, src in sorted(gathered, key=lambda t: -t[0].conf):
            clash = False
            for k, _ in kept:
                if _iou(line.box, k.box) > 0.4:
                    clash = True
                    break
            if not clash:
                kept.append((line, src))
        self.last_sources = {l.text: s for l, s in kept}
        return _clean([l for l, _ in kept])


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


ENGINES = {
    "tesseract": TesseractEngine,
    "easyocr": EasyOCREngine,
    "paddle": PaddleOCREngine,
}


def get_engine(name: str) -> Engine:
    """Build one engine by short name (``tesseract``, ``easyocr``, ``paddle``)."""
    try:
        return ENGINES[name]()
    except KeyError:
        raise ValueError(f"unknown engine {name!r}; pick one of {sorted(ENGINES)}") from None
