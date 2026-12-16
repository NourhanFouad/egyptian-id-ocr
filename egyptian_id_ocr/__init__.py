"""Egyptian national ID card OCR: detection, OCR, field parsing, validation.

Public entry points::

    from egyptian_id_ocr import CardReader, TesseractEngine
    result = CardReader(TesseractEngine()).read("card.jpg")
    result.as_dict()
"""
from .engines import EasyOCREngine, Engine, HybridEngine, Line, PaddleOCREngine, TesseractEngine, get_engine
from .national_id import NationalId, build, parse
from .pipeline import CardReader, CardResult

__all__ = [
    "CardReader", "CardResult", "Engine", "Line",
    "TesseractEngine", "EasyOCREngine", "PaddleOCREngine", "HybridEngine", "get_engine",
    "NationalId", "parse", "build",
]
__version__ = "0.1.0"
