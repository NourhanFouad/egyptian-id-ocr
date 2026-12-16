import datetime as dt

import pytest

from egyptian_id_ocr import national_id as nid


def test_build_parse_roundtrip():
    n = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    assert len(n) == 14 and n.isdigit()
    r = nid.parse(n)
    assert r.valid
    assert r.birth_date == dt.date(1998, 5, 12)
    assert r.governorate_code == "01" and r.governorate_en == "Cairo"
    assert r.gender == "male"


def test_century_digit_selects_1900s_or_2000s():
    old = nid.build(dt.date(1964, 9, 4), "02", 555, male=False)
    new = nid.build(dt.date(2004, 1, 30), "21", 777, male=False)
    assert old[0] == "2" and new[0] == "3"
    assert nid.parse(old).birth_date == dt.date(1964, 9, 4)
    assert nid.parse(new).birth_date == dt.date(2004, 1, 30)


def test_gender_parity():
    male = nid.parse(nid.build(dt.date(1990, 3, 3), "12", 4321, male=True))
    female = nid.parse(nid.build(dt.date(1990, 3, 3), "12", 4321, male=False))
    assert male.gender == "male" and female.gender == "female"


def test_impossible_date_is_rejected():
    good = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    broken = good[:3] + "0230" + good[7:]      # 30 February
    r = nid.parse(broken)
    assert not r.valid
    assert any("not a real date" in reason for reason in r.reasons)


def test_unknown_governorate_is_rejected():
    good = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    broken = good[:7] + "99" + good[9:]
    r = nid.parse(broken)
    assert not r.valid
    assert any("governorate" in reason for reason in r.reasons)


def test_century_digit_must_be_2_or_3():
    r = nid.parse("1" + nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)[1:])
    assert not r.valid
    assert any("century" in reason for reason in r.reasons)


def test_eastern_arabic_digits_are_read():
    good = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    r = nid.parse(nid.to_arabic_digits(good))
    assert r.valid and r.digits == good


def test_checksum_is_opt_in():
    good = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    wrong_check = good[:13] + str((int(good[13]) + 1) % 10)
    assert nid.parse(wrong_check).valid is True          # default: not enforced
    assert nid.parse(good, verify_checksum=True).checksum_ok is True
    r = nid.parse(wrong_check, verify_checksum=True)
    assert r.checksum_ok is False and not r.valid


def test_short_or_empty_input_is_reported_not_raised():
    for text in ("", "1234", "لا يوجد رقم"):
        r = nid.parse(text)
        assert not r.valid and r.reasons


def test_spaces_and_dashes_are_tolerated():
    good = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    spaced = f"{good[:4]} {good[4:9]} - {good[9:]}"
    assert nid.parse(spaced).digits == good
