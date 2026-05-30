"""Image loading and orientation correction before OCR."""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

# Max side length for quick orientation probes (full OCR runs once after).
_PROBE_MAX_SIDE = 800
_DESKEW_MAX_ANGLE = 12.0

FindDobFn = Callable[[str], tuple[Optional[object], float]]


def load_image_bgr(image_path: str) -> Optional[np.ndarray]:
    """Load image as BGR, applying EXIF orientation from phone cameras."""
    try:
        with Image.open(image_path) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image)
            rgb = np.array(pil_image.convert("RGB"))
    except OSError:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _rotate_image(image: np.ndarray, quarter_turns: int) -> np.ndarray:
    turns = quarter_turns % 4
    if turns == 0:
        return image
    if turns == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if turns == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _score_detections(detections: list, find_dob: FindDobFn) -> float:
    """Prefer orientations where DOB text is found; otherwise use OCR signal strength."""
    if not detections:
        return 0.0

    lines = [text for _, text, _ in detections]
    confidences = [conf for _, _, conf in detections]
    raw_text = "\n".join(lines)
    dob, dob_confidence = find_dob(raw_text)

    if dob is not None:
        return 10_000.0 + dob_confidence * 100.0

    avg_confidence = sum(confidences) / len(confidences)
    return len(detections) * 10.0 + avg_confidence * 100.0


def detect_best_rotation(
    image: np.ndarray,
    reader,
    find_dob: FindDobFn,
) -> int:
    """
    Try 0/90/180/270° rotations on a downscaled copy; return quarter-turns clockwise.
    """
    probe_image = _resize_max_side(image, _PROBE_MAX_SIDE)
    best_turns = 0
    best_score = -1.0

    for quarter_turns in range(4):
        candidate = _rotate_image(probe_image, quarter_turns)
        detections = reader.readtext(candidate)
        score = _score_detections(detections, find_dob)
        if score > best_score:
            best_score = score
            best_turns = quarter_turns

    return best_turns


def deskew_image(image: np.ndarray) -> np.ndarray:
    """Correct small in-plane skew using edge pixels (typical handheld tilt)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    coords = np.column_stack(np.where(edges > 0))

    if len(coords) < 100:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5 or abs(angle) > _DESKEW_MAX_ANGLE:
        return image

    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def prepare_image_for_ocr(
    image: np.ndarray,
    reader,
    find_dob: FindDobFn,
) -> np.ndarray:
    """Apply rotation detection and light deskew so EasyOCR sees upright text."""
    quarter_turns = detect_best_rotation(image, reader, find_dob)
    corrected = _rotate_image(image, quarter_turns)
    return deskew_image(corrected)
