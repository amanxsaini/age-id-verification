from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from core.pipeline.quality import assess_image_quality


@pytest.fixture
def sharp_image(tmp_path: Path) -> Path:
    """High-contrast checkerboard — high Laplacian variance."""
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    for y in range(0, 200, 20):
        for x in range(0, 200, 20):
            color = 255 if ((x // 20) + (y // 20)) % 2 == 0 else 40
            image[y : y + 20, x : x + 20] = color
    path = tmp_path / "sharp.jpg"
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def blurry_image(tmp_path: Path) -> Path:
    """Heavily blurred image — low Laplacian variance."""
    image = np.full((200, 200, 3), 128, dtype=np.uint8)
    blurred = cv2.GaussianBlur(image, (51, 51), 0)
    path = tmp_path / "blurry.jpg"
    cv2.imwrite(str(path), blurred)
    return path


def test_sharp_image_passes(sharp_image: Path, monkeypatch):
    monkeypatch.setattr(config, "MIN_BLUR_SCORE", 80.0)
    result = assess_image_quality(str(sharp_image))
    assert result.passed is True
    assert result.blur_score >= 80.0
    payload = result.to_dict()
    assert payload["blurStatus"] == "Good"
    assert payload["overallStatus"] == "Good"


def test_blurry_image_fails(blurry_image: Path, monkeypatch):
    monkeypatch.setattr(config, "MIN_BLUR_SCORE", 80.0)
    result = assess_image_quality(str(blurry_image))
    assert result.passed is False
    assert "blurry" in result.message.lower()
    payload = result.to_dict()
    assert payload["blurStatus"] == "Needs Improvement"
    assert payload["overallStatus"] == "Needs Improvement"


def test_missing_file_fails(tmp_path: Path):
    result = assess_image_quality(str(tmp_path / "missing.jpg"))
    assert result.passed is False
