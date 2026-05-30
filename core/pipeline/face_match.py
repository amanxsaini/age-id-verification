"""
Compare the face on the ID card photo to faces in the live video.

Uses MediaPipe Face Mesh with pose-normalized landmarks and the best-matching
frame from the clip (first frame is often a bad pose for comparison).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config
from core.pipeline.face_mesh_utils import (
    _candidate_views,
    create_face_mesh,
    landmarks_from_bgr,
    landmarks_from_image_path,
)

# Stable landmark subset (eyes, nose, mouth, jaw) — less noise than all 468 points.
_MATCH_INDICES = sorted(
    {
        33, 133, 157, 158, 159, 160, 161, 246, 249,
        362, 263, 373, 374, 380, 385, 386, 387, 388,
        1, 2, 4, 5, 6, 168, 197, 195,
        10, 152, 234, 454, 323, 361, 172, 136,
    }
)


@dataclass
class FaceMatchResult:
    passed: bool
    distance: float
    message: str

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "distance": round(self.distance, 4),
            "message": self.message,
        }


def _select_landmarks(landmarks: np.ndarray) -> np.ndarray:
    max_index = len(landmarks) - 1
    indices = [i for i in _MATCH_INDICES if i <= max_index]
    return landmarks[indices]


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Center and scale so comparison is invariant to position and face size in frame."""
    centered = landmarks - landmarks.mean(axis=0)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-8:
        return centered
    return centered / scale


def compute_landmark_distance(id_landmarks: np.ndarray, video_landmarks: np.ndarray) -> float:
    """Mean distance after normalizing both landmark sets."""
    id_pts = normalize_landmarks(_select_landmarks(id_landmarks))
    video_pts = normalize_landmarks(_select_landmarks(video_landmarks))
    count = min(len(id_pts), len(video_pts))
    if count == 0:
        return 1.0
    diff = id_pts[:count] - video_pts[:count]
    return float(np.mean(np.linalg.norm(diff, axis=1)))


def _sample_video_frames(video_path: str, max_samples: int = 16) -> list[np.ndarray]:
    capture = cv2.VideoCapture(video_path)
    frames: list[np.ndarray] = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frames.append(frame)
    finally:
        capture.release()

    if not frames:
        return []

    if len(frames) <= max_samples:
        return frames

    indices = np.linspace(0, len(frames) - 1, max_samples, dtype=int)
    return [frames[index] for index in indices]


def _best_video_distance(
    id_landmarks: np.ndarray,
    video_path: str,
    face_mesh,
) -> tuple[Optional[np.ndarray], float]:
    """Try several frames and views; return landmarks with lowest distance to ID."""
    best_distance = float("inf")
    best_landmarks = None

    for frame in _sample_video_frames(video_path):
        for candidate in _candidate_views(frame, id_document=False):
            video_landmarks = landmarks_from_bgr(candidate, face_mesh)
            if video_landmarks is None:
                continue
            distance = compute_landmark_distance(id_landmarks, video_landmarks)
            if distance < best_distance:
                best_distance = distance
                best_landmarks = video_landmarks

    return best_landmarks, best_distance


def compare_id_face_to_video(id_image_path: str, video_path: str) -> FaceMatchResult:
    """
    Verify the person in the webcam clip matches the portrait on the ID card.
    Lower distance = more similar face geometry.
    """
    try:
        with create_face_mesh(static_image_mode=True) as face_mesh:
            id_landmarks = landmarks_from_image_path(
                id_image_path, face_mesh, id_document=True
            )
            if id_landmarks is None:
                return FaceMatchResult(
                    passed=False,
                    distance=1.0,
                    message=(
                        "No face found on the ID card photo. Fill the frame with the card, "
                        "ensure the portrait is sharp, and avoid glare."
                    ),
                )

            video_landmarks, distance = _best_video_distance(
                id_landmarks, video_path, face_mesh
            )
    except Exception:
        return FaceMatchResult(
            passed=False,
            distance=1.0,
            message="Face comparison could not run. Check MediaPipe installation.",
        )

    if video_landmarks is None:
        return FaceMatchResult(
            passed=False,
            distance=1.0,
            message="No face found in the live video. Face the camera and try again.",
        )

    if distance <= config.MAX_FACE_MATCH_DISTANCE:
        return FaceMatchResult(
            passed=True,
            distance=distance,
            message="Live video face matches the ID photo.",
        )

    return FaceMatchResult(
        passed=False,
        distance=distance,
        message=(
            f"Live video face does not match the ID photo (score {distance:.3f}, "
            f"need ≤ {config.MAX_FACE_MATCH_DISTANCE:.3f}). "
            "Use your own card, look at the camera, and record in good light."
        ),
    )


def compare_id_face_to_video_frame(id_image_path: str, video_frame_path: str) -> FaceMatchResult:
    """Compare ID to a single saved frame (used in unit tests)."""
    try:
        with create_face_mesh(static_image_mode=True) as face_mesh:
            id_landmarks = landmarks_from_image_path(
                id_image_path, face_mesh, id_document=True
            )
            video_landmarks = landmarks_from_image_path(video_frame_path, face_mesh)
    except Exception:
        return FaceMatchResult(
            passed=False,
            distance=1.0,
            message="Face comparison could not run. Check MediaPipe installation.",
        )

    if id_landmarks is None:
        return FaceMatchResult(
            passed=False,
            distance=1.0,
            message="No face found on the ID card photo.",
        )

    if video_landmarks is None:
        return FaceMatchResult(
            passed=False,
            distance=1.0,
            message="No face found in the live video frame.",
        )

    distance = compute_landmark_distance(id_landmarks, video_landmarks)
    passed = distance <= config.MAX_FACE_MATCH_DISTANCE
    return FaceMatchResult(
        passed=passed,
        distance=distance,
        message="Live video face matches the ID photo."
        if passed
        else "Live video face does not match the ID photo.",
    )
