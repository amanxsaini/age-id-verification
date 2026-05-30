"""Image quality checks using OpenCV."""

from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class QualityResult:
    blur_score: float
    brightness: float
    passed: bool
    message: str

    def to_dict(self) -> dict:
        blur_status = _blur_status(self.blur_score)
        brightness_status = _brightness_status(self.brightness)
        return {
            "blurScore": self.blur_score,
            "brightness": self.brightness,
            "blurStatus": blur_status,
            "brightnessStatus": brightness_status,
            "overallStatus": "Good" if self.passed else "Needs Improvement",
            "passed": self.passed,
            "message": self.message,
        }


def _blur_status(blur_score: float) -> str:
    if blur_score >= config.MIN_BLUR_SCORE:
        return "Good"
    return "Needs Improvement"


def _brightness_status(brightness: float) -> str:
    if config.MIN_BRIGHTNESS <= brightness <= config.MAX_BRIGHTNESS:
        return "Good"
    if brightness < config.MIN_BRIGHTNESS:
        return "Too Dark"
    return "Too Bright"


def assess_image_quality(image_path: str) -> QualityResult:
    """
    Score image sharpness (Laplacian variance) and brightness (grayscale mean).
    Higher blur_score means a sharper image.
    """
    image = cv2.imread(image_path)
    if image is None:
        return QualityResult(
            blur_score=0.0,
            brightness=0.0,
            passed=False,
            message="Could not read image file.",
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    if blur_score < config.MIN_BLUR_SCORE:
        return QualityResult(
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            passed=False,
            message="Image is too blurry. Please retake or upload a clearer photo.",
        )

    if brightness < config.MIN_BRIGHTNESS:
        return QualityResult(
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            passed=False,
            message="Image is too dark.",
        )

    if brightness > config.MAX_BRIGHTNESS:
        return QualityResult(
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            passed=False,
            message="Image is overexposed or too bright.",
        )

    return QualityResult(
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        passed=True,
        message="Image quality OK.",
    )
