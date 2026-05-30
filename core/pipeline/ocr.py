"""Extract date of birth from ID images using EasyOCR."""

from dataclasses import dataclass
from datetime import date, datetime
import re
from typing import Optional

import cv2

import config
from core.pipeline.preprocess import load_image_bgr, prepare_image_for_ocr

_reader = None


def _get_reader():
    global _reader
    import easyocr

    if _reader is None:
        _reader = easyocr.Reader(
            config.EASYOCR_LANGUAGES,
            gpu=config.EASYOCR_GPU,
            verbose=False,
        )
    return _reader


DOB_KEYWORD_PATTERNS = [
    r"जन्म[ \t]*तिथि[:\-]*[ \t]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})",
    r"Date of Birth[:\-]*[ \t]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})",
    r"DOB[:\-]*[ \t]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})",
]
GENERAL_DATE_PATTERN = r"\d{2}[\/\-]\d{2}[\/\-]\d{4}"


@dataclass
class OCRResult:
    dob: Optional[date]
    confidence: float
    raw_text: str
    message: str

    def to_dict(self) -> dict:
        return {
            "dob": self.dob.strftime("%d-%m-%Y") if self.dob else None,
            "confidence": round(self.confidence, 2),
            "message": self.message,
        }


def _parse_date_string(dob_str: str) -> Optional[date]:
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(dob_str, fmt).date()
        except ValueError:
            continue
    return None


def find_dob_in_text(text: str) -> tuple[Optional[date], float]:
    """Public wrapper used by tests and extract_dob_from_image."""
    return _find_dob_in_text(text)


def _find_dob_in_text(text: str) -> tuple[Optional[date], float]:
    for pattern in DOB_KEYWORD_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            parsed = _parse_date_string(match.group(1))
            if parsed:
                return parsed, 0.9

    for candidate in re.findall(GENERAL_DATE_PATTERN, text):
        parsed = _parse_date_string(candidate)
        if parsed:
            return parsed, 0.6

    return None, 0.0


def extract_dob_from_image(image_path: str) -> OCRResult:
    image = load_image_bgr(image_path)
    if image is None:
        return OCRResult(
            dob=None,
            confidence=0.0,
            raw_text="",
            message="Could not read image for OCR.",
        )

    reader = _get_reader()
    image = prepare_image_for_ocr(image, reader, _find_dob_in_text)
    detections = reader.readtext(image)

    if not detections:
        return OCRResult(
            dob=None,
            confidence=0.0,
            raw_text="",
            message="No text detected on the ID image.",
        )

    lines = [text for _, text, _ in detections]
    confidences = [conf for _, _, conf in detections]
    raw_text = "\n".join(lines)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    dob, dob_confidence = _find_dob_in_text(raw_text)
    if dob:
        return OCRResult(
            dob=dob,
            confidence=round(max(avg_confidence, dob_confidence) * 100, 2),
            raw_text=raw_text,
            message="Date of birth found.",
        )

    return OCRResult(
        dob=None,
        confidence=round(avg_confidence * 100, 2),
        raw_text=raw_text,
        message="Date of birth not found. Try a clearer photo of the ID.",
    )


def calculate_age(dob: date) -> int:
    today = datetime.today().date()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
