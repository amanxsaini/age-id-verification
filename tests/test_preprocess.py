from datetime import date
from unittest.mock import MagicMock

import cv2
import numpy as np

from core.pipeline.preprocess import (
    _rotate_image,
    _score_detections,
    detect_best_rotation,
    deskew_image,
)


def test_rotate_image_quarter_turns():
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    rotated = _rotate_image(image, 1)
    assert rotated.shape == (4, 3)


def test_score_detections_prefers_dob():
    detections = [([[0, 0]], "Date of Birth: 15/03/2000", 0.8)]

    def find_dob(text):
        if "15/03/2000" in text:
            return date(2000, 3, 15), 0.9
        return None, 0.0

    assert _score_detections(detections, find_dob) > _score_detections([], find_dob)


def test_detect_best_rotation_picks_upright_text():
    image = np.ones((120, 400, 3), dtype=np.uint8) * 255
    cv2.putText(
        image,
        "Date of Birth: 15/03/2000",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
    )

    def fake_readtext(img):
        if img.shape[0] < img.shape[1]:
            return [([[0, 0]], "Date of Birth: 15/03/2000", 0.9)]
        return [([[0, 0]], "xx", 0.1)]

    reader = MagicMock()
    reader.readtext.side_effect = fake_readtext

    def find_dob(text):
        if "15/03/2000" in text:
            return date(2000, 3, 15), 0.9
        return None, 0.0

    assert detect_best_rotation(image, reader, find_dob) == 0


def test_deskew_returns_image_when_few_edges():
    blank = np.ones((50, 50, 3), dtype=np.uint8) * 255
    assert deskew_image(blank).shape == blank.shape
