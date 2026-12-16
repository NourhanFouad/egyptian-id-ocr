import cv2
import numpy as np

from egyptian_id_ocr.detect import detect_and_warp, find_card_quad, order_quad, warp_card


def _scene(angle=0, offset=(60, 40)):
    canvas = np.full((700, 1000, 3), 35, np.uint8)
    card = np.full((200, 317, 3), 240, np.uint8)
    cv2.rectangle(card, (0, 0), (316, 199), (10, 10, 10), 3)
    m = cv2.getRotationMatrix2D((158, 100), angle, 1.0)
    m[0, 2] += offset[0]
    m[1, 2] += offset[1]
    warped = cv2.warpAffine(card, m, (1000, 700), borderValue=(35, 35, 35))
    canvas = np.where(warped > 60, warped, canvas)
    return canvas


def test_order_quad_returns_corners_in_reading_order():
    pts = [[10, 90], [90, 10], [10, 10], [90, 90]]
    ordered = order_quad(pts)
    assert ordered[0].tolist() == [10, 10]
    assert ordered[2].tolist() == [90, 90]


def test_finds_a_straight_card():
    quad = find_card_quad(_scene(0))
    assert quad is not None
    w, h = cv2.boundingRect(quad.astype("float32"))[2:]
    assert 280 < w < 360 and 160 < h < 240


def test_finds_a_rotated_card():
    assert find_card_quad(_scene(12)) is not None


def test_warp_produces_the_requested_size():
    quad = find_card_quad(_scene(0))
    out = warp_card(_scene(0), quad, (500, 315))
    assert out.shape[:2] == (315, 500)


def test_blank_image_returns_full_frame_not_a_guess():
    blank = np.full((400, 600, 3), 255, np.uint8)
    warped, quad, info = detect_and_warp(blank)
    assert quad is None
    assert info["detected"] is False
    assert warped.shape[:2] == blank.shape[:2]
