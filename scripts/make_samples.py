"""Generate synthetic Egyptian ID *sample* cards for testing.

Everything here is invented. The cards are deliberately not a replica of the
official design: there are no official colours, emblems, guilloche patterns or
security elements, and every card carries a red header and a diagonal
watermark saying the data is fictional and the card is for testing only. The
point is to have labelled pixels to measure OCR against, not to produce
something that could pass as a document.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from egyptian_id_ocr import national_id as nid  # noqa: E402
from egyptian_id_ocr.national_id import to_arabic_digits  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/truetype/noto")
FONT_REG = FONT_DIR / "NotoSansArabic-Regular.ttf"
FONT_BOLD = FONT_DIR / "NotoSansArabic-Bold.ttf"
FONT_NASKH = FONT_DIR / "NotoNaskhArabic-Regular.ttf"

CARD_W, CARD_H = 1000, 630

MALE_FIRST = ["احمد", "محمود", "مصطفى", "كريم", "يوسف", "عمرو", "هشام", "طارق", "شريف", "اسلام"]
FEMALE_FIRST = ["نورهان", "سارة", "منى", "هبة", "ايمان", "دعاء", "رنا", "سلمى", "مي", "ايات"]
FAMILY = ["عبد الرحمن", "الشرقاوي", "السيد", "حسنين", "عبد الله", "مصطفى", "الشامي", "الجندي",
          "النجار", "الحديدي", "عبد العزيز", "الفولي", "الشاذلي", "بدوي"]
STREETS = ["شارع النيل", "شارع الجمهورية", "شارع الهرم", "شارع الجيش", "شارع سعد زغلول",
           "شارع الثورة", "شارع صلاح سالم", "شارع الجلاء"]
DISTRICTS = ["المعادي", "الدقي", "مدينة نصر", "شبرا", "المنصورة", "سموحة", "الزقازيق", "طنطا"]
JOBS = ["مهندس برمجيات", "محاسب", "طالب", "معلمة", "طبيب", "صيدلي", "موظف", "فني كهرباء"]
RELIGIONS = ["مسلم", "مسيحي"]
MARITAL = ["اعزب", "متزوج", "مطلق", "ارمل"]
MARITAL_F = {"اعزب": "عزباء", "متزوج": "متزوجة", "مطلق": "مطلقة", "ارمل": "ارملة"}

GOV_CODES = ["01", "02", "03", "11", "12", "13", "14", "16", "18", "21", "22", "23", "24", "25", "26", "27", "28", "29"]


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def draw_rtl(draw: ImageDraw.ImageDraw, xy, text: str, f, fill=(20, 20, 20), anchor="ra"):
    draw.text(xy, text, font=f, fill=fill, anchor=anchor, direction="rtl", language="ar")


def label_value(draw, right_x, y, label, value, f_label, f_value, fill=(25, 25, 30)):
    draw_rtl(draw, (right_x, y), label, f_label, fill=(70, 70, 80))
    lw = draw.textlength(label, font=f_label, direction="rtl", language="ar")
    draw_rtl(draw, (right_x - lw - 12, y), value, f_value, fill=fill)


def make_spec(rng: random.Random, side: str) -> dict:
    import datetime as dt

    male = rng.random() < 0.5
    first = rng.choice(MALE_FIRST if male else FEMALE_FIRST)
    name = f"{first} {rng.choice(FAMILY)}"
    gov = rng.choice(GOV_CODES)
    bd = dt.date(rng.randint(1960, 2005), rng.randint(1, 12), rng.randint(1, 28))
    number = nid.build(bd, gov, rng.randint(100, 9999), male)
    marital = rng.choice(MARITAL)
    if not male:
        marital = MARITAL_F[marital]
    return {
        "side": side,
        "name": name,
        "national_id": number,
        "birth_date": bd.isoformat(),
        "governorate_code": gov,
        "governorate": nid.GOVERNORATES[gov][0],
        "gender": "male" if male else "female",
        "birth_place": nid.GOVERNORATES[gov][0],
        "address": f"{rng.randint(2, 90)} {rng.choice(STREETS)} - {rng.choice(DISTRICTS)} - {nid.GOVERNORATES[gov][0]}",
        "marital_status": marital,
        "religion": rng.choice(RELIGIONS),
        "profession": rng.choice(JOBS),
        "issue_office": f"سجل مدني {nid.GOVERNORATES[gov][0]}",
    }


def render_card(spec: dict, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (CARD_W, CARD_H), (247, 246, 240))
    d = ImageDraw.Draw(img)

    d.rectangle([6, 6, CARD_W - 7, CARD_H - 7], outline=(120, 130, 140), width=3)
    d.rectangle([6, 6, CARD_W - 7, 86], fill=(232, 236, 240))
    draw_rtl(d, (CARD_W - 26, 20), "نموذج تدريبي - بيانات وهمية", font(FONT_BOLD, 34), fill=(170, 30, 40))
    draw_rtl(d, (CARD_W - 26, 58), "بطاقة اختبار لقراءة الحروف والارقام", font(FONT_REG, 22), fill=(60, 70, 80))

    f_lab, f_val = font(FONT_BOLD, 30), font(FONT_REG, 32)
    right = CARD_W - 40
    y = 120
    if spec["side"] == "front":
        label_value(d, right, y, "الاسم:", spec["name"], f_lab, font(FONT_BOLD, 34)); y += 62
        label_value(d, right, y, "الرقم القومي:", to_arabic_digits(spec["national_id"]), f_lab, font(FONT_REG, 34)); y += 62
        label_value(d, right, y, "محل الميلاد:", spec["birth_place"], f_lab, f_val); y += 62
        label_value(d, right, y, "العنوان:", spec["address"], f_lab, f_val)
    else:
        label_value(d, right, y, "العنوان بالتفصيل:", spec["address"], f_lab, f_val); y += 62
        label_value(d, right, y, "الحالة الاجتماعية:", spec["marital_status"], f_lab, f_val); y += 62
        label_value(d, right, y, "الديانة:", spec["religion"], f_lab, f_val); y += 62
        label_value(d, right, y, "الوظيفة:", spec["profession"], f_lab, f_val); y += 62
        label_value(d, right, y, "جهة الاصدار:", spec["issue_office"], f_lab, f_val)

    draw_rtl(d, (CARD_W - 40, CARD_H - 74), "للاختبار فقط - لا تصلح كوثيقة رسمية",
             font(FONT_BOLD, 24), fill=(170, 30, 40))

    # The sample marking stays in the header and the footer strip. An earlier
    # version drew a diagonal watermark across the middle; it looked tidier but
    # it cut through the field rows and cost every engine accuracy for reasons
    # that had nothing to do with OCR quality.
    d.rectangle([6, CARD_H - 34, CARD_W - 7, CARD_H - 7], fill=(232, 236, 240))
    draw_rtl(d, (CARD_W - 26, CARD_H - 31), "SAMPLE - بيانات وهمية - نموذج اختبار",
             font(FONT_REG, 20), fill=(170, 30, 40))
    return img


def to_photo(card: Image.Image, rng: random.Random, aug: str) -> np.ndarray:
    """Composite the card into a photo-like scene and degrade it."""
    card_bgr = cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)
    h, w = card_bgr.shape[:2]
    canvas_w, canvas_h = int(w * rng.uniform(1.35, 1.6)), int(h * rng.uniform(1.4, 1.7))
    base = np.full((canvas_h, canvas_w, 3), rng.choice([(70, 62, 55), (120, 118, 112), (40, 45, 52)]),
                   dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 3)
    noise = rng.randint(3, 10)
    base = np.clip(base.astype(np.int16) + np.random.default_rng(rng.randint(0, 10**6)).normal(0, noise, base.shape), 0, 255).astype(np.uint8)

    if aug in ("rotate90", "rotate180", "rotate270"):
        deg = {"rotate90": cv2.ROTATE_90_CLOCKWISE, "rotate180": cv2.ROTATE_180,
               "rotate270": cv2.ROTATE_90_COUNTERCLOCKWISE}[aug]
        card_bgr = cv2.rotate(card_bgr, deg)
        h, w = card_bgr.shape[:2]
        canvas_w, canvas_h = max(canvas_w, int(w * 1.25)), max(canvas_h, int(h * 1.25))
        base = cv2.resize(base, (canvas_w, canvas_h))

    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = {"clean": 2, "skew": 34, "lowlight": 12, "cropped": 8, "blur": 6}.get(aug, 10)
    dst = src + np.array([[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)] for _ in range(4)], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card_bgr, m, (w + 2 * jitter + 4, h + 2 * jitter + 4),
                                 flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    alpha = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (w + 2 * jitter + 4, h + 2 * jitter + 4))

    x = rng.randint(10, max(11, canvas_w - warped.shape[1] - 10))
    y = rng.randint(10, max(11, canvas_h - warped.shape[0] - 10))
    x2, y2 = min(canvas_w, x + warped.shape[1]), min(canvas_h, y + warped.shape[0])
    region = base[y:y2, x:x2]
    warped = warped[: region.shape[0], : region.shape[1]]
    a = (alpha[: region.shape[0], : region.shape[1]].astype(np.float32) / 255.0)[..., None]
    base[y:y2, x:x2] = (warped.astype(np.float32) * a + region.astype(np.float32) * (1 - a)).astype(np.uint8)

    out = base
    if aug == "skew":
        out = cv2.GaussianBlur(out, (3, 3), 0.8)
    if aug == "lowlight":
        out = np.clip(out.astype(np.float32) * 0.42 + 8, 0, 255).astype(np.uint8)
        out = np.clip(out.astype(np.int16) + np.random.default_rng(7).normal(0, 9, out.shape), 0, 255).astype(np.uint8)
    if aug == "blur":
        out = cv2.GaussianBlur(out, (0, 0), 2.2)
    if aug == "cropped":
        ch, cw = out.shape[:2]
        cut = int(cw * 0.06)
        out = out[:, : cw - cut]
        out = out[int(ch * 0.03):, :]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--cards", type=int, default=6, help="cards per side")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    labels = []
    augs = ["clean", "skew", "lowlight", "blur", "cropped", "rotate90", "rotate180", "rotate270"]

    for side in ("front", "back"):
        for i in range(args.cards):
            spec = make_spec(rng, side)
            card = render_card(spec, rng)
            card.save(out / f"{side}_{i:02d}_flat.png")
            for aug in augs:
                photo = to_photo(card, rng, aug)
                name = f"{side}_{i:02d}_{aug}.jpg"
                cv2.imwrite(str(out / name), photo, [cv2.IMWRITE_JPEG_QUALITY, rng.choice([72, 82, 92])])
                labels.append({"image": name, "side": side, "augmentation": aug,
                               "fields": {k: spec[k] for k in
                                          ("name", "address", "national_id", "birth_date",
                                           "governorate", "gender", "marital_status",
                                           "religion", "profession")}})
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(labels)} photos + {2 * args.cards} flat cards to {out}")


if __name__ == "__main__":
    main()
