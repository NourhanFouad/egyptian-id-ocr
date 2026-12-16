from egyptian_id_ocr.normalize import (digits_only, normalize, repair_text,
                                       similarity, to_arabic_digits, to_ascii_digits)


def test_digit_scripts_convert_both_ways():
    assert to_ascii_digits("٢٦٤٠٩٠٤٠٢٦٠٩١٢") == "26409040260912"
    assert to_ascii_digits("۱۲۳") == "123"
    assert to_arabic_digits("264") == "٢٦٤"


def test_normalize_folds_alef_and_yeh_but_keeps_ta_marbuta_by_default():
    assert normalize("أحمد") == normalize("احمد")
    assert normalize("مصطفى") == normalize("مصطفي")
    assert normalize("فاطمة") != normalize("فاطمه")
    assert normalize("فاطمة", fold_ta_marbuta=True) == normalize("فاطمه", fold_ta_marbuta=True)


def test_normalize_strips_tatweel_diacritics_and_punctuation():
    assert normalize("مـحـمـد") == "محمد"
    assert normalize("مُحَمَّد") == "محمد"
    assert normalize("الاسم: مصطفى.") == "الاسم مصطفي"


def test_repair_text_fixes_known_ocr_confusions():
    assert repair_text("کريم") == "كريم"
    assert repair_text("یوسف") == "يوسف"
    assert repair_text("سارة") == "سارة"          # untouched when already correct


def test_similarity_is_one_for_equal_and_low_for_unrelated():
    assert similarity("مصطفى الشامي", "مصطفي الشامى") == 1.0
    assert similarity("مصطفى", "سلمى") < 0.6


def test_digits_only_handles_eastern_numerals():
    assert digits_only("الرقم ٢٦٤٠-٩٠٤٠") == "26409040"
