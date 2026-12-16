"""Streamlit demo: upload a card photo, see the read.

Run with::

    streamlit run app.py
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import streamlit as st

from egyptian_id_ocr.detect import detect_and_warp
from egyptian_id_ocr.engines import EasyOCREngine, HybridEngine, PaddleOCREngine, TesseractEngine
from egyptian_id_ocr.pipeline import CardReader, EnsembleReader

st.set_page_config(page_title="Egyptian ID card reader", layout="wide")

FIELD_LABELS = {
    "name": "Full name / الاسم",
    "address": "Address / العنوان",
    "national_id": "National ID / الرقم القومي",
    "birth_date": "Birth date (derived)",
    "governorate": "Governorate (derived)",
    "gender": "Gender (derived)",
    "birth_place": "Birth place / محل الميلاد",
    "marital_status": "Marital status / الحالة الاجتماعية",
    "religion": "Religion / الديانة",
    "profession": "Profession / الوظيفة",
    "issue_office": "Issuing office / جهة الإصدار",
}


@st.cache_resource(show_spinner=False)
def get_engine(name: str):
    if name == "Tesseract (ara)":
        return TesseractEngine(tessdata_dir="tessdata")
    if name == "EasyOCR (ar+en)":
        return EasyOCREngine()
    if name == "PaddleOCR (ar)":
        return PaddleOCREngine()
    return HybridEngine([TesseractEngine(tessdata_dir="tessdata"), EasyOCREngine(), PaddleOCREngine()])


def overlay(image: np.ndarray, quad) -> np.ndarray:
    out = image.copy()
    if quad is not None:
        cv2.polylines(out, [quad.astype(int)], True, (0, 200, 0), 4)
    return out


st.title("Egyptian national ID reader")
st.caption("Samples only. This demo reads a card photo; it does not verify a document.")

with st.sidebar:
    engine_name = st.selectbox("OCR engine", ["Ensemble (EasyOCR + Tesseract)", "EasyOCR (ar+en)",
                                              "Tesseract (ara)", "PaddleOCR (ar)", "Hybrid"])
    side = st.selectbox("Card side", ["auto", "front", "back"])
    rotations = st.checkbox("Search 0/90/180/270 for the right way up", value=True)
    uploaded = st.file_uploader("Card photo", type=["jpg", "jpeg", "png", "webp"])

if not uploaded:
    st.info("Upload a photo of the card. Rotated, skewed and dim photos are the interesting ones.")
    st.stop()

data = np.frombuffer(uploaded.read(), np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_COLOR)
if image is None:
    st.error("That file is not an image this app can decode.")
    st.stop()

with st.spinner("Reading the card ..."):
    if engine_name.startswith("Ensemble"):
        members = [EasyOCREngine(), TesseractEngine(tessdata_dir="tessdata")]
        missing = [m.name for m in members if not m.available()[0]]
        if missing:
            st.error("Ensemble needs EasyOCR and Tesseract with ara.traineddata; missing: "
                     + ", ".join(missing))
            st.stop()
        reader = EnsembleReader(members, try_rotations=rotations, refine=True)
    else:
        engine = get_engine(engine_name)
        ok, why = engine.available()
        if not ok:
            st.error(f"{engine_name} is not available here: {why}")
            st.stop()
        reader = CardReader(engine, try_rotations=rotations, refine=engine_name.startswith("EasyOCR"))
    result = reader.read(image, side=side)
    warped, quad, _ = detect_and_warp(image)

left, right = st.columns(2)
with left:
    st.subheader("Detected card")
    st.image(cv2.cvtColor(overlay(image, quad), cv2.COLOR_BGR2RGB), use_container_width=True)
with right:
    st.subheader("Flattened crop")
    st.image(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), use_container_width=True)

if result.needs_better_photo:
    st.warning("Needs a better photo: " + "; ".join(result.reasons))
else:
    st.success(f"Read complete in {result.quality['seconds']} s "
               f"(rotation {result.quality['rotation_applied']}°, side: {result.side})")

st.subheader("Fields")
rows = []
for key, f in result.fields.items():
    rows.append({
        "field": FIELD_LABELS.get(key, key),
        "value": f.value or "",
        "confidence": round(f.confidence, 1),
        "source": f.method,
    })
if rows:
    st.dataframe(rows, use_container_width=True, hide_index=True)
else:
    st.write("No fields found.")

nid = result.national_id or {}
if nid.get("digits"):
    st.subheader("National ID breakdown")
    cols = st.columns(4)
    cols[0].metric("Valid", "yes" if nid["valid"] else "no")
    cols[1].metric("Birth date", nid.get("birth_date") or "-")
    cols[2].metric("Governorate", nid.get("governorate_en") or "-")
    cols[3].metric("Gender", nid.get("gender") or "-")
    if not nid["valid"]:
        st.warning("; ".join(nid.get("reasons") or []))

with st.expander("Raw JSON"):
    st.code(json.dumps(result.as_dict(), ensure_ascii=False, indent=2), language="json")
