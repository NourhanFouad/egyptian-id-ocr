"""Parse and validate the Egyptian national ID number (الرقم القومي).

Field layout (Minister of Interior decree 1121/1995, art. 3):

    d1        century: 2 -> 1900-1999, 3 -> 2000-2099
    d2-d7     birth date, YYMMDD
    d8-d9     governorate of birth code
    d10-d13   serial number; d13 parity is widely read as sex (odd male, even female)
    d14       check digit

Provenance and limits
---------------------
The decree names the fields and their widths, but it does not publish the
arithmetic of the check digit, an exhaustive governorate table, or a rule that
d13 parity encodes sex. Those three are community conventions. See the README
section "Provenance and limits". The consequences here:

* the 14-digit shape, the century digit and the birth date are enforced;
* the governorate must be a known code;
* sex parity is reported, but a number is not rejected on it;
* the check digit is verified only when ``verify_checksum=True``, because
  rejecting real numbers against an unpublished algorithm is worse than
  accepting one mistyped digit.

Every function here works on ASCII digits. Convert Eastern Arabic numerals
first with :func:`egyptian_id_ocr.normalize.to_ascii_digits`.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from typing import Optional

#: governorate of birth codes -> (Arabic name, English name)
GOVERNORATES: dict[str, tuple[str, str]] = {
    "01": ("القاهرة", "Cairo"),
    "02": ("الإسكندرية", "Alexandria"),
    "03": ("بورسعيد", "Port Said"),
    "04": ("السويس", "Suez"),
    "11": ("دمياط", "Damietta"),
    "12": ("الدقهلية", "Dakahlia"),
    "13": ("الشرقية", "Sharqia"),
    "14": ("القليوبية", "Qalyubia"),
    "15": ("كفر الشيخ", "Kafr El Sheikh"),
    "16": ("الغربية", "Gharbia"),
    "17": ("المنوفية", "Monufia"),
    "18": ("البحيرة", "Beheira"),
    "19": ("الإسماعيلية", "Ismailia"),
    "21": ("الجيزة", "Giza"),
    "22": ("بني سويف", "Beni Suef"),
    "23": ("الفيوم", "Fayoum"),
    "24": ("المنيا", "Minia"),
    "25": ("أسيوط", "Asyut"),
    "26": ("سوهاج", "Sohag"),
    "27": ("قنا", "Qena"),
    "28": ("أسوان", "Aswan"),
    "29": ("الأقصر", "Luxor"),
    "31": ("البحر الأحمر", "Red Sea"),
    "32": ("الوادي الجديد", "New Valley"),
    "33": ("مطروح", "Matruh"),
    "34": ("شمال سيناء", "North Sinai"),
    "35": ("جنوب سيناء", "South Sinai"),
    "88": ("خارج مصر", "Born abroad"),
}

#: weights of the community reverse-engineered mod-11 check digit
CHECKSUM_WEIGHTS = (2, 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2)

_ID_RE = re.compile(r"\d{14}")


def checksum_digit(first13: str) -> int:
    """Return the check digit for the first 13 digits (community algorithm).

    Weights ``CHECKSUM_WEIGHTS`` over digits 1-13, ``11 - (sum % 11)``, with
    10 and 11 mapped to 0. The Egyptian authorities do not publish this
    arithmetic; see the module docstring.
    """
    if len(first13) != 13 or not first13.isdigit():
        raise ValueError("need 13 digits")
    total = sum(int(d) * w for d, w in zip(first13, CHECKSUM_WEIGHTS))
    check = 11 - (total % 11)
    return 0 if check in (10, 11) else check


def build(birth_date: _dt.date, governorate: str, serial: int, male: bool) -> str:
    """Build a *synthetic* 14-digit number. Used only to make test fixtures."""
    if governorate not in GOVERNORATES:
        raise ValueError(f"unknown governorate code {governorate!r}")
    century = "2" if birth_date.year < 2000 else "3"
    yy = birth_date.year % 100
    head = f"{century}{yy:02d}{birth_date.month:02d}{birth_date.day:02d}{governorate}"
    # d13 parity encodes sex; keep the other serial digits as given
    s = f"{serial:04d}"[:3] + ("1" if male else "2")
    first13 = head + s
    return first13 + str(checksum_digit(first13))


@dataclass
class NationalId:
    """Result of parsing one national ID number."""

    raw: str
    digits: str = ""
    valid: bool = False
    reasons: list[str] = field(default_factory=list)
    birth_date: Optional[_dt.date] = None
    century: Optional[str] = None
    governorate_code: Optional[str] = None
    governorate_ar: Optional[str] = None
    governorate_en: Optional[str] = None
    gender: Optional[str] = None          # "male" | "female"
    serial: Optional[str] = None
    check_digit: Optional[int] = None
    checksum_ok: Optional[bool] = None    # None when not verified

    def as_dict(self) -> dict:
        out = {
            "raw": self.raw,
            "digits": self.digits,
            "valid": self.valid,
            "reasons": self.reasons,
            "birth_date": self.birth_date.isoformat() if self.birth_date else None,
            "century": self.century,
            "governorate_code": self.governorate_code,
            "governorate_ar": self.governorate_ar,
            "governorate_en": self.governorate_en,
            "gender": self.gender,
            "serial": self.serial,
            "check_digit": self.check_digit,
            "checksum_ok": self.checksum_ok,
        }
        return out


def find_candidates(text: str) -> list[str]:
    """Every 14-digit run in ``text`` (ASCII digits assumed)."""
    return _ID_RE.findall(text or "")


def parse(text: str, verify_checksum: bool = False) -> NationalId:
    """Parse one number, keeping the first 14-digit run found.

    Never raises for bad input: an unparseable string comes back with
    ``valid=False`` and a reason.
    """
    from .normalize import to_ascii_digits

    raw = text or ""
    # cards print the number in groups, and OCR inserts spaces: drop anything
    # that is not a digit before looking for the 14-digit run
    cleaned = re.sub(r"[^0-9]", "", to_ascii_digits(raw))
    candidates = find_candidates(cleaned)
    res = NationalId(raw=raw.strip())
    if not candidates:
        res.reasons.append("no 14-digit run found")
        return res

    digits = candidates[0]
    res.digits = digits
    res.century = digits[0]
    res.governorate_code = digits[7:9]
    res.serial = digits[9:13]
    res.check_digit = int(digits[13])

    if digits[0] not in ("2", "3"):
        res.reasons.append(f"century digit {digits[0]!r} is not 2 or 3")
    else:
        year = int(digits[0]) * 100 + 1900 - 100 if digits[0] == "2" else 2000 + int(digits[1:3])
        # digit '2' means 1900+YY, digit '3' means 2000+YY
        year = (1900 if digits[0] == "2" else 2000) + int(digits[1:3])
        try:
            res.birth_date = _dt.date(year, int(digits[3:5]), int(digits[5:7]))
        except ValueError as exc:
            res.reasons.append(f"birth date {digits[1:7]} is not a real date ({exc})")

    gov = GOVERNORATES.get(res.governorate_code)
    if gov:
        res.governorate_ar, res.governorate_en = gov
    else:
        res.reasons.append(f"governorate code {res.governorate_code!r} is not a known code")

    res.gender = "male" if int(digits[12]) % 2 == 1 else "female"

    if verify_checksum:
        expected = checksum_digit(digits[:13])
        res.checksum_ok = expected == res.check_digit
        if not res.checksum_ok:
            res.reasons.append(
                f"check digit {res.check_digit} does not match the community algorithm "
                f"(expected {expected}); the official algorithm is unpublished, "
                "so treat this as a hint, not proof"
            )

    res.valid = not res.reasons
    return res


def to_arabic_digits(text: str) -> str:
    """ASCII digits -> Eastern Arabic numerals (what the card prints)."""
    table = {str(i): chr(0x0660 + i) for i in range(10)}
    return "".join(table.get(ch, ch) for ch in text)
