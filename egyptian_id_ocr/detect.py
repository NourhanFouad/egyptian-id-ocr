"""Find the card in a phone photo and flatten it.

A phone photo of an ID card is a quadrilateral somewhere in a bigger scene,
often rotated, sometimes with the card's own frame blending into the table.
The steps here are deliberately classical (Canny + contours + perspective
warp): they are fast, they need no model download, and they fail loudly with
``quad=None`` instead of inventing a crop.
"""
from __future__ import annotations

import cv2
import numpy as np

#: ISO/IEC 7810 ID-1 card, 85.60 x 53.98 mm
CARD_ASPECT = 85.60 / 53.98


def order_quad(pts) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype="float32",
    )


def _sides(quad: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = quad
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    return float(w), float(h)


def _plausible(quad: np.ndarray, img_area: float, min_area_ratio: float) -> bool:
    w, h = _sides(quad)
    if min(w, h) < 20:
        return False
    if w * h < img_area * min_area_ratio:
        return False
    if w * h > img_area * 0.98:
        # the "card" is the whole frame: there is nothing to detect here
        return False
    ratio = max(w, h) / min(w, h)
    return 1.10 <= ratio <= 2.60


def find_card_quad(bgr: np.ndarray, min_area_ratio: float = 0.06):
    """Return the card's four corners, or ``None`` when nothing fits.

    Tries two Canny thresholds, then a bright-region fallback (a card on a
    dark table, or one whose border is a colour change rather than an edge).
    """
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates: list[tuple[float, np.ndarray, str]] = []
    for lo, hi in ((60, 180), (30, 90), (100, 250)):
        edges = cv2.Canny(blur, lo, hi)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
            if cv2.contourArea(c) < img_area * min_area_ratio:
                continue
            peri = cv2.arcLength(c, True)
            for eps in (0.02, 0.03, 0.05, 0.08):
                approx = cv2.approxPolyDP(c, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = order_quad(approx)
                    if _plausible(quad, img_area, min_area_ratio):
                        candidates.append((cv2.contourArea(approx), quad, f"canny{lo}"))
                    break

    if not candidates:
        # bright-region fallback: threshold, close, take the largest blob
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            if cv2.contourArea(c) < img_area * min_area_ratio:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(c))
            quad = order_quad(box)
            if _plausible(quad, img_area, min_area_ratio):
                candidates.append((cv2.contourArea(c), quad, "otsu-rect"))
                break

    if not candidates:
        return None
    return max(candidates, key=lambda t: t[0])[1]


def warp_card(bgr: np.ndarray, quad: np.ndarray, out_size=(1000, 630)) -> np.ndarray:
    """Perspective-correct ``quad`` into a straight ``out_size`` card image."""
    tw, th = out_size
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(order_quad(quad), dst)
    return cv2.warpPerspective(bgr, m, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def detect_and_warp(bgr: np.ndarray, out_size=(1000, 630)) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Detect, warp, and describe what happened.

    When no quad is found the whole frame is returned unchanged with
    ``info['method'] == 'full-frame'`` so the caller can still try OCR and
    report a low-quality result instead of dropping the photo.
    """
    quad = find_card_quad(bgr)
    h, w = bgr.shape[:2]
    if quad is None:
        return bgr.copy(), None, {"method": "full-frame", "detected": False, "area_ratio": 1.0}
    warped = warp_card(bgr, quad, out_size)
    area = cv2.contourArea(quad.astype("float32"))
    return warped, quad, {
        "method": "quad",
        "detected": True,
        "area_ratio": round(float(area) / float(h * w), 4),
        "corners": quad.tolist(),
    }


def rotations(bgr: np.ndarray):
    """Yield ``(degrees, image)`` for 0/90/180/270, so an upside-down photo works."""
    for deg in (0, 90, 180, 270):
        if deg == 0:
            yield deg, bgr
        else:
            yield deg, cv2.rotate(bgr, {90: cv2.ROTATE_90_CLOCKWISE,
                                        180: cv2.ROTATE_180,
                                        270: cv2.ROTATE_90_COUNTERCLOCKWISE}[deg])
