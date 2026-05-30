"""Shared MediaPipe helpers for face landmarks (legacy solutions API, mediapipe 0.10.9)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

import config


def create_face_mesh(*, static_image_mode: bool = False):
    """static_image_mode=True is required for reliable detection on ID card stills."""
    import mediapipe as mp

    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5 if not static_image_mode else 0.3,
        min_tracking_confidence=0.5,
    )


def landmarks_from_bgr(image_bgr: np.ndarray, face_mesh) -> Optional[np.ndarray]:
    """Return (N, 2) normalized x,y landmarks for the first detected face."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    rgb_frame = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    if not results.multi_face_landmarks:
        return None

    landmarks = results.multi_face_landmarks[0].landmark
    return np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float64)


def _crop_largest_face(image_bgr: np.ndarray, min_confidence: float) -> Optional[np.ndarray]:
    """Find face with BlazeFace and return a padded crop (helps small Aadhaar portraits)."""
    import mediapipe as mp

    height, width = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=min_confidence,
    ) as detector:
        results = detector.process(rgb)

    if not results.detections:
        return None

    def _area(detection) -> float:
        box = detection.location_data.relative_bounding_box
        return box.width * box.height

    detection = max(results.detections, key=_area)
    box = detection.location_data.relative_bounding_box

    x1 = int(box.xmin * width)
    y1 = int(box.ymin * height)
    x2 = int((box.xmin + box.width) * width)
    y2 = int((box.ymin + box.height) * height)

    pad_w = int((x2 - x1) * 0.25)
    pad_h = int((y2 - y1) * 0.25)
    x1 = max(0, x1 - pad_w)
    y1 = max(0, y1 - pad_h)
    x2 = min(width, x2 + pad_w)
    y2 = min(height, y2 + pad_h)

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def _candidate_views(image_bgr: np.ndarray, *, id_document: bool) -> list[np.ndarray]:
    """Build image variants to try when the first Face Mesh pass finds nothing."""
    candidates = [image_bgr]
    height, width = image_bgr.shape[:2]

    face_crop = _crop_largest_face(image_bgr, config.ID_FACE_DETECTION_CONFIDENCE)
    if face_crop is not None:
        candidates.insert(0, face_crop)

    longest = max(height, width)
    if longest < 1400:
        scale = min(2.5, 1400 / longest)
        enlarged = cv2.resize(
            image_bgr,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        candidates.append(enlarged)
        if face_crop is not None:
            candidates.append(
                cv2.resize(
                    face_crop,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                )
            )

    if id_document and width > height * 1.2:
        # Aadhaar portrait is usually on the right half of the card.
        split_x = int(width * 0.42)
        candidates.append(image_bgr[:, split_x:])

    return candidates


def landmarks_from_image_path(
    image_path: str,
    face_mesh,
    *,
    id_document: bool = False,
) -> Optional[np.ndarray]:
    image = cv2.imread(image_path)
    if image is None:
        return None

    for candidate in _candidate_views(image, id_document=id_document):
        landmarks = landmarks_from_bgr(candidate, face_mesh)
        if landmarks is not None:
            return landmarks
    return None
