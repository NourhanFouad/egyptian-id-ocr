"""Image preparation for OCR.

Nothing clever: upscale small crops, equalise local contrast, and offer a
binarised variant. Arabic text loses more than Latin text when a threshold
eats thin strokes, so CLAHE on grey is the default and Otsu is an extra
variant that the caller may try, not the only choice.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def upscale(img: np.ndarray, min_side: int = 1000) -> np.ndarray:
    """Scale up so the shorter side is at least ``min_side`` pixels."""
    h, w = img.shape[:2]
    short = min(h, w)
    if short >= min_side:
        return img
    scale = min_side / float(short)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def deskew(gray: np.ndarray, max_angle: float = 8.0) -> np.ndarray:
    """Straighten a small residual tilt left over after the perspective warp."""
    th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    coords = cv2.findNonZero(th)
    if coords is None or len(coords) < 50:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle > 45:
        angle -= 90
    if abs(angle) > max_angle:
        return gray
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def variants(bgr: np.ndarray, min_side: int = 1000) -> dict[str, np.ndarray]:
    """Named grey variants to feed an OCR engine, best first.

    Denoising comes before contrast: on a low-light phone photo the noise is
    what makes an engine invent text, and CLAHE happily amplifies it.
    """
    img = upscale(bgr, min_side)
    gray = to_gray(img)
    gray = cv2.fastNlMeansDenoising(gray, None, 7, 7, 21)
    gray = deskew(gray)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    denoised = cv2.fastNlMeansDenoising(clahe, None, 7, 7, 21)
    blur = cv2.GaussianBlur(denoised, (3, 3), 0)
    otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return {"clahe": clahe, "denoise": denoised, "otsu": otsu}
