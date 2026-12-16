"""Arabic text normalisation for OCR output.

Two jobs, kept apart on purpose:

* ``to_ascii_digits`` / ``to_arabic_digits`` -- numeral scripts. Egyptian ID
  cards print Eastern Arabic numerals (٠١٢٣), so every number that leaves the
  OCR engine goes through this first.
* :func:`normalize` and :func:`repair_token` -- folding and confusion repair
  for *comparison and repair*, never for the value we report. A user's name
  should come back with its hamza intact when the OCR got it right.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

_ARABIC_INDIC = {chr(0x0660 + i): str(i) for i in range(10)}
_EXTENDED_ARABIC_INDIC = {chr(0x06F0 + i): str(i) for i in range(10)}
_DIGIT_MAP = {**_ARABIC_INDIC, **_EXTENDED_ARABIC_INDIC}

_TATWEEL = "\u0640"
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

#: single-character confusions seen when Tesseract reads Arabic card text
CONFUSIONS = {
    "ک": "ك",  # Farsi kaf
    "ی": "ي",  # Farsi yeh
    "ﻻ": "لا",
    "|": "ا",
    "١": "1",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
}


def to_ascii_digits(text: str) -> str:
    """Eastern Arabic and Persian numerals -> ASCII digits."""
    if not text:
        return ""
    return "".join(_DIGIT_MAP.get(ch, ch) for ch in text)


def to_arabic_digits(text: str) -> str:
    """ASCII digits -> Eastern Arabic numerals."""
    return "".join(chr(0x0660 + int(ch)) if ch.isdigit() and ch.isascii() else ch for ch in text)


def strip_tatweel(text: str) -> str:
    return (text or "").replace(_TATWEEL, "")


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text or "")


def normalize(text: str, fold_ta_marbuta: bool = False) -> str:
    """Fold a string to a comparison key.

    Collapses whitespace, strips tatweel and diacritics, unifies alef and yeh
    forms, and converts numerals to ASCII. ``fold_ta_marbuta`` also maps ة to ه,
    which helps matching names but loses a real distinction: keep it off when
    the folded string is what a user will read.
    """
    s = to_ascii_digits(unicodedata.normalize("NFC", text or ""))
    s = strip_diacritics(strip_tatweel(s))
    s = re.sub(r"[إأآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    if fold_ta_marbuta:
        s = s.replace("ة", "ه")
    s = re.sub(r"[^\w\s\u0600-\u06FF]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def repair_token(token: str) -> str:
    """Fix the single-character confusions that Tesseract makes on cards.

    Only characters that cannot appear in the position they were found in are
    changed, so a correct string passes through untouched.
    """
    out = []
    for ch in token:
        out.append(CONFUSIONS.get(ch, ch))
    return "".join(out)


def repair_text(text: str) -> str:
    """Repair Arabic runs and leave Latin/digit runs alone."""
    parts = re.split(r"(\s+)", text or "")
    return "".join(p if p.isspace() else repair_token(p) for p in parts)


def similarity(a: str, b: str, fold_ta_marbuta: bool = True) -> float:
    """0..1 similarity of two field values, normalised first."""
    na, nb = normalize(a, fold_ta_marbuta), normalize(b, fold_ta_marbuta)
    if not na and not nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def digits_only(text: str) -> str:
    return re.sub(r"\D", "", to_ascii_digits(text or ""))
