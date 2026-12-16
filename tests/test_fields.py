from egyptian_id_ocr.engines import Line
from egyptian_id_ocr.fields import cluster_rows, extract_fields, guess_side, missing_required


def L(text, x, y, w=200, h=40, conf=85.0):
    return Line(text, conf, (x, y, w, h))


def test_label_and_value_in_one_line():
    lines = [L("الاسم: مصطفى الشامي", 400, 120)]
    fields = extract_fields(lines)
    assert fields["name"].value == "مصطفى الشامي"
    assert fields["name"].method == "label-inline"


def test_value_in_a_separate_box_on_the_same_row_is_joined_right_to_left():
    # Arabic reads right to left: the label is the rightmost box
    lines = [L("الاسم:", 800, 120, 160, 40), L("مصطفى", 620, 122, 160, 38), L("الشامي", 460, 121, 150, 40)]
    fields = extract_fields(lines)
    assert fields["name"].value == "مصطفى الشامي"


def test_value_wrapped_onto_the_next_row():
    lines = [L("العنوان:", 800, 120, 160, 40), L("66 شارع الجيش - المعادي - الإسكندرية", 300, 180, 660, 40)]
    fields = extract_fields(lines)
    assert fields["address"].value.startswith("66 شارع الجيش")


def test_national_id_found_by_regex_when_layout_is_broken():
    lines = [L("٢٦٤٠٩٠٤٠٢٦٠٩١٢", 500, 300, 300, 40)]
    fields = extract_fields(lines)
    assert fields["national_id"].value == "26409040260912"
    assert fields["national_id"].method == "regex"


def test_rows_are_ordered_top_to_bottom_and_lines_right_to_left():
    lines = [L("ب", 100, 200), L("أ", 400, 100), L("ج", 300, 100)]
    rows = cluster_rows(lines)
    assert [r.text.split()[0] for r in rows] == ["أ", "ب"]
    assert rows[0].text == "أ ج"


def test_side_guess_uses_back_only_labels():
    front = [L("الاسم: مصطفى", 500, 100), L("الرقم القومي: ٢٦٤٠٩٠٤٠٢٦٠٩١٢", 400, 160)]
    back = [L("الحالة الاجتماعية: متزوج", 500, 100), L("الديانة: مسلم", 500, 160),
            L("الوظيفة: محاسب", 500, 220)]
    assert guess_side(front) == "front"
    assert guess_side(back) == "back"


def test_missing_required_names_what_is_absent():
    fields = extract_fields([L("الاسم: مصطفى", 500, 100)])
    assert "national_id" in missing_required(fields, "front")
    assert missing_required(fields, "back") == ["marital_status", "religion", "profession"]


def test_best_14_repairs_one_dropped_digit():
    import datetime as dt

    from egyptian_id_ocr import national_id as nid
    from egyptian_id_ocr.refine import best_14

    good = nid.build(dt.date(1998, 5, 12), "01", 1234, male=True)
    repaired, changed = best_14(good[:-1])          # one digit short
    assert changed is True and repaired is not None
    assert nid.parse(repaired).valid
    assert best_14(good) == (good, False)


def test_merge_prefers_a_valid_number_and_a_complete_address():
    from egyptian_id_ocr.ensemble import merge
    from egyptian_id_ocr.fields import Field

    a = {"national_id": Field("26304032435219", 90.0, "regex"),
         "address": Field("22 شارع", 95.0, "label-inline")}
    b = {"national_id": Field("11111111111111", 99.0, "label-inline"),
         "address": Field("22 شارع الجمهورية - سموحة - المنيا", 80.0, "label-inline")}
    merged, winners = merge({"easyocr": a, "tesseract": b})
    assert merged["national_id"].value == "26304032435219"
    assert winners["national_id"] == "easyocr"
    assert merged["address"].value.endswith("المنيا")
    assert winners["address"] == "tesseract"
