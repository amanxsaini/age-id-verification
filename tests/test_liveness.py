from unittest.mock import MagicMock, patch

import numpy as np

from core.pipeline.liveness import compute_blink_threshold, count_blinks, verify_liveness


class TestComputeBlinkThreshold:
    def test_adaptive_lowers_when_open_eyes_high(self):
        ears = [0.32, 0.31, 0.30, 0.29, 0.15, 0.14, 0.30, 0.31]
        threshold = compute_blink_threshold(ears)
        assert threshold < 0.25

    def test_falls_back_with_few_samples(self):
        assert compute_blink_threshold([0.3, 0.31]) == 0.21


class TestCountBlinks:
    def test_single_blink_detected(self):
        # Open eyes (~0.30), closed (~0.15), open again (~0.30)
        ear_sequence = [0.30, 0.30, 0.15, 0.14, 0.30, 0.31]
        blinks = count_blinks(ear_sequence, threshold=0.21, min_closed_frames=2)
        assert blinks == 1

    def test_no_blink_when_eyes_stay_open(self):
        ear_sequence = [0.30, 0.29, 0.31, 0.30]
        blinks = count_blinks(ear_sequence, threshold=0.21, min_closed_frames=2)
        assert blinks == 0

    def test_no_blink_on_brief_closure(self):
        # Only one frame below threshold — not enough for a full blink
        ear_sequence = [0.30, 0.18, 0.30, 0.31]
        blinks = count_blinks(ear_sequence, threshold=0.21, min_closed_frames=2)
        assert blinks == 0

    def test_two_blinks_detected(self):
        ear_sequence = [
            0.30, 0.15, 0.14, 0.30,
            0.30, 0.15, 0.14, 0.30,
        ]
        blinks = count_blinks(ear_sequence, threshold=0.21, min_closed_frames=2)
        assert blinks == 2


class TestVerifyLiveness:
    def _mock_video_capture(self, frame_count: int = 6):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        reads = [(True, frame)] * frame_count + [(False, None)]
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.side_effect = reads
        return mock_capture

    def _mock_face_mesh(self):
        face_mesh = MagicMock()
        mock_results = MagicMock()
        mock_results.multi_face_landmarks = [MagicMock()]
        face_mesh.process.return_value = mock_results
        context = MagicMock()
        context.__enter__.return_value = face_mesh
        return context

    @patch(
        "core.pipeline.liveness.compute_ear",
        side_effect=[
            0.30, 0.30, 0.30, 0.30, 0.15, 0.14, 0.15, 0.14, 0.30, 0.31, 0.30, 0.31,
        ],
    )
    @patch("core.pipeline.face_mesh_utils.create_face_mesh")
    @patch("core.pipeline.liveness.cv2.VideoCapture")
    def test_verify_liveness_passes_with_blink(self, mock_vc, mock_face_mesh, _mock_ear):
        mock_vc.return_value = self._mock_video_capture()
        mock_face_mesh.return_value = self._mock_face_mesh()

        result = verify_liveness("fake.webm")

        assert result.passed is True
        assert result.blinks >= 1

    @patch("core.pipeline.liveness.compute_ear", return_value=0.30)
    @patch("core.pipeline.face_mesh_utils.create_face_mesh")
    @patch("core.pipeline.liveness.cv2.VideoCapture")
    def test_verify_liveness_fails_without_blink(self, mock_vc, mock_face_mesh, _mock_ear):
        mock_vc.return_value = self._mock_video_capture()
        mock_face_mesh.return_value = self._mock_face_mesh()

        result = verify_liveness("fake.webm")

        assert result.passed is False
        assert result.blinks == 0

    @patch("core.pipeline.liveness.cv2.VideoCapture")
    def test_verify_liveness_fails_when_video_unreadable(self, mock_vc):
        mock_vc.return_value.isOpened.return_value = False

        result = verify_liveness("missing.webm")

        assert result.passed is False
        assert "Could not open" in result.message

    @patch("core.pipeline.face_mesh_utils.create_face_mesh")
    @patch("core.pipeline.liveness.cv2.VideoCapture")
    def test_verify_liveness_fails_without_face(self, mock_vc, mock_face_mesh):
        mock_vc.return_value = self._mock_video_capture()
        mock_mesh = MagicMock()
        mock_mesh.__enter__.return_value.process.return_value = MagicMock(
            multi_face_landmarks=None
        )
        mock_face_mesh.return_value = mock_mesh

        result = verify_liveness("fake.webm")

        assert result.passed is False
        assert "No face detected" in result.message
