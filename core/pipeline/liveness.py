"""
Liveness detection — proves a real person is in front of the camera.

Uses MediaPipe Face Mesh to track eye landmarks and counts blinks via
Eye Aspect Ratio (EAR): when EAR drops below a threshold then rises again,
that counts as one blink.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config

# MediaPipe landmark indices for the six points around each eye (EAR formula).
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]


@dataclass
class LivenessResult:
    passed: bool
    blinks: int
    message: str

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "blinks": self.blinks,
            "message": self.message,
        }


def _landmark_point(landmark) -> np.ndarray:
    """Convert a MediaPipe normalized landmark to a 2D numpy point."""
    return np.array([landmark.x, landmark.y], dtype=np.float64)


def compute_ear(landmarks, eye_indices: list[int]) -> float:
    """
    Eye Aspect Ratio (EAR): vertical eye opening divided by horizontal width.

    When the eye closes, vertical distances shrink and EAR drops sharply.
    Typical open-eye EAR ~ 0.25–0.35; closed eye ~ 0.15 or lower.
    """
    points = [_landmark_point(landmarks[index]) for index in eye_indices]

    # Horizontal distance between outer corners (indices 0 and 3 in our list).
    horizontal = np.linalg.norm(points[0] - points[3]) + 1e-6

    # Two vertical distances between opposing eyelid points.
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])

    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def compute_blink_threshold(ear_values: list[float]) -> float:
    """
    Per-video EAR threshold from open-eye frames (75th percentile).

    Webcam distance and lighting change absolute EAR; a fixed threshold misses blinks.
    """
    if len(ear_values) < 4:
        return config.EAR_BLINK_THRESHOLD

    open_ref = float(np.percentile(ear_values, 75))
    adaptive = open_ref * 0.70
    return max(min(adaptive, config.EAR_BLINK_THRESHOLD), 0.12)


def count_blinks(ear_values: list[float], threshold: float, min_closed_frames: int) -> int:
    """
    Count blinks from a sequence of per-frame EAR values.

    A blink = EAR stays below threshold for at least min_closed_frames,
    then rises back above threshold.
    """
    blinks = 0
    closed_frames = 0
    was_closed = False

    for ear in ear_values:
        if ear < threshold:
            closed_frames += 1
            if closed_frames >= min_closed_frames:
                was_closed = True
        else:
            if was_closed:
                blinks += 1
            closed_frames = 0
            was_closed = False

    return blinks


def verify_liveness(video_path: str) -> LivenessResult:
    """
    Analyze a webcam recording and confirm at least one eye blink occurred.

    Steps:
        1. Open the video with OpenCV.
        2. Run MediaPipe Face Mesh on each frame.
        3. Compute average EAR across both eyes per frame.
        4. Count blinks and pass if count >= MIN_BLINKS_REQUIRED.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return LivenessResult(
            passed=False,
            blinks=0,
            message="Could not open liveness video file.",
        )

    ear_values: list[float] = []
    frames_read = 0

    from core.pipeline.face_mesh_utils import create_face_mesh

    try:
        with create_face_mesh() as face_mesh:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frames_read += 1

                # MediaPipe expects RGB; OpenCV gives BGR.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)

                if not results.multi_face_landmarks:
                    continue

                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = compute_ear(landmarks, LEFT_EYE_INDICES)
                right_ear = compute_ear(landmarks, RIGHT_EYE_INDICES)
                ear_values.append((left_ear + right_ear) / 2.0)

    finally:
        capture.release()

    if frames_read < 3:
        return LivenessResult(
            passed=False,
            blinks=0,
            message=(
                "Could not read enough video frames. Record again in Chrome/Safari, "
                "face the camera, and blink once during the clip."
            ),
        )

    if not ear_values:
        return LivenessResult(
            passed=False,
            blinks=0,
            message="No face detected in the video. Face the camera and try again.",
        )

    threshold = compute_blink_threshold(ear_values)
    blinks = count_blinks(
        ear_values,
        threshold=threshold,
        min_closed_frames=config.EAR_CLOSED_FRAMES,
    )

    if blinks >= config.MIN_BLINKS_REQUIRED:
        return LivenessResult(
            passed=True,
            blinks=blinks,
            message=f"Liveness confirmed ({blinks} blink(s) detected).",
        )

    return LivenessResult(
        passed=False,
        blinks=blinks,
        message=(
            f"No blink detected ({len(ear_values)} face frames analyzed). "
            "Record again, look at the camera, and blink once clearly during recording."
        ),
    )
