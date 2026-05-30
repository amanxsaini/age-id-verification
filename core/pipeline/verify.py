"""Run the full verification pipeline: quality, liveness, OCR, age gate."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from core.pipeline.face_match import compare_id_face_to_video
from core.pipeline.liveness import verify_liveness
from core.pipeline.ocr import calculate_age, extract_dob_from_image
from core.pipeline.quality import assess_image_quality

import config


@dataclass
class VerificationResult:
    success: bool
    dob: Optional[str]
    age: Optional[int]
    age_verified: bool
    id_quality: dict
    selfie_quality: dict
    liveness: dict
    face_match: dict
    ocr: dict
    message: str

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "dob": self.dob,
            "age": self.age,
            "ageVerified": self.age_verified,
            "idQuality": self.id_quality,
            "selfieQuality": self.selfie_quality,
            "liveness": self.liveness,
            "faceMatch": self.face_match,
            "ocr": self.ocr,
            "message": self.message,
        }


def _empty_result(message: str, **kwargs) -> VerificationResult:
    """Build a failed result with sensible defaults for missing fields."""
    defaults = {
        "success": False,
        "dob": None,
        "age": None,
        "age_verified": False,
        "id_quality": {},
        "selfie_quality": {},
        "liveness": {},
        "face_match": {},
        "ocr": {},
        "message": message,
    }
    defaults.update(kwargs)
    return VerificationResult(**defaults)


def _pdf_to_image(pdf_path: str, output_path: str) -> str:
    from pdf2image import convert_from_bytes
    from pdf2image.exceptions import PDFInfoNotInstalledError

    try:
        with open(pdf_path, "rb") as pdf_file:
            pages = convert_from_bytes(pdf_file.read())
    except PDFInfoNotInstalledError:
        raise ValueError(
            "PDF upload requires Poppler (pdfinfo). On macOS: brew install poppler. "
            "Or upload a JPG/PNG photo of your ID instead."
        ) from None

    if not pages:
        raise ValueError("PDF has no pages.")
    pages[0].save(output_path, "JPEG")
    return output_path


def _prepare_id_image(id_path: str, temp_dir: Path) -> str:
    if id_path.lower().endswith(".pdf"):
        converted = temp_dir / "id_converted.jpg"
        return _pdf_to_image(id_path, str(converted))
    return id_path


def _extract_frame_from_video(video_path: str, output_path: str) -> bool:
    """Save the middle frame — usually better pose than the first frame."""
    capture = cv2.VideoCapture(video_path)
    frames: list = []
    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                break
            frames.append(frame)
        if not frames:
            return False
        middle = frames[len(frames) // 2]
        return cv2.imwrite(output_path, middle)
    finally:
        capture.release()


def run_verification(id_path: str, video_path: str, temp_dir: Path) -> VerificationResult:
    """
    Pipeline order (liveness before OCR to avoid wasted compute on spoofs):
        1. ID quality check (OpenCV)
        2. Liveness check (MediaPipe blink detection)
        3. Face match — ID photo vs live video frame
        4. OCR / DOB extraction (EasyOCR)
        5. Video frame quality check (OpenCV)
        6. Age gate (18+)
    """
    try:
        id_image_path = _prepare_id_image(id_path, temp_dir)
    except ValueError as exc:
        return _empty_result(str(exc))

    id_quality = assess_image_quality(id_image_path)
    if not id_quality.passed:
        return _empty_result(
            id_quality.message,
            id_quality=id_quality.to_dict(),
        )

    liveness_result = verify_liveness(video_path)
    if not liveness_result.passed:
        return _empty_result(
            liveness_result.message,
            id_quality=id_quality.to_dict(),
            liveness=liveness_result.to_dict(),
        )

    face_match_result = compare_id_face_to_video(id_image_path, video_path)
    if not face_match_result.passed:
        return _empty_result(
            face_match_result.message,
            id_quality=id_quality.to_dict(),
            liveness=liveness_result.to_dict(),
            face_match=face_match_result.to_dict(),
        )

    frame_path = temp_dir / "frame.jpg"
    if not _extract_frame_from_video(video_path, str(frame_path)):
        return _empty_result(
            "Could not read the liveness video. Please record again.",
            id_quality=id_quality.to_dict(),
            liveness=liveness_result.to_dict(),
            face_match=face_match_result.to_dict(),
        )

    ocr_result = extract_dob_from_image(id_image_path)
    if not ocr_result.dob:
        return _empty_result(
            ocr_result.message,
            id_quality=id_quality.to_dict(),
            liveness=liveness_result.to_dict(),
            face_match=face_match_result.to_dict(),
            ocr=ocr_result.to_dict(),
        )

    frame_quality = assess_image_quality(str(frame_path))
    if not frame_quality.passed:
        return _empty_result(
            frame_quality.message,
            dob=ocr_result.dob.strftime("%d-%m-%Y"),
            age=calculate_age(ocr_result.dob),
            id_quality=id_quality.to_dict(),
            selfie_quality=frame_quality.to_dict(),
            liveness=liveness_result.to_dict(),
            face_match=face_match_result.to_dict(),
            ocr=ocr_result.to_dict(),
        )

    age = calculate_age(ocr_result.dob)
    age_verified = age >= config.MIN_AGE

    return VerificationResult(
        success=age_verified,
        dob=ocr_result.dob.strftime("%d-%m-%Y"),
        age=age,
        age_verified=age_verified,
        id_quality=id_quality.to_dict(),
        selfie_quality=frame_quality.to_dict(),
        liveness=liveness_result.to_dict(),
        face_match=face_match_result.to_dict(),
        ocr=ocr_result.to_dict(),
        message="Verified" if age_verified else f"Must be at least {config.MIN_AGE} years old.",
    )
