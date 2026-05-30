import numpy as np

from core.pipeline.face_match import (
    compute_landmark_distance,
    compare_id_face_to_video_frame,
    normalize_landmarks,
)


def test_compute_landmark_distance_identical():
    points = np.zeros((468, 2), dtype=np.float64)
    assert compute_landmark_distance(points, points) == 0.0


def test_normalize_landmarks_scales_invariant():
    base = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    scaled = base * 5.0 + 3.0
    assert np.allclose(normalize_landmarks(base), normalize_landmarks(scaled), atol=1e-6)


def test_compare_faces_passes_when_landmarks_match(monkeypatch):
    landmarks = np.zeros((468, 2), dtype=np.float64)

    class FakeMesh:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "core.pipeline.face_match.create_face_mesh",
        lambda **_kwargs: FakeMesh(),
    )
    monkeypatch.setattr(
        "core.pipeline.face_match.landmarks_from_image_path",
        lambda _path, _mesh, **kwargs: landmarks.copy(),
    )
    monkeypatch.setattr("core.pipeline.face_match.config.MAX_FACE_MATCH_DISTANCE", 0.5)

    result = compare_id_face_to_video_frame("id.jpg", "frame.jpg")
    assert result.passed is True


def test_compare_faces_fails_when_landmarks_differ(monkeypatch):
    id_landmarks = np.zeros((468, 2), dtype=np.float64)
    video_landmarks = np.ones((468, 2), dtype=np.float64)

    class FakeMesh:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("core.pipeline.face_match.create_face_mesh", lambda **_kwargs: FakeMesh())

    def fake_landmarks(path, _mesh):
        return id_landmarks if "id" in path else video_landmarks

    monkeypatch.setattr("core.pipeline.face_match.landmarks_from_image_path", fake_landmarks)
    monkeypatch.setattr("core.pipeline.face_match.config.MAX_FACE_MATCH_DISTANCE", 0.05)

    result = compare_id_face_to_video_frame("id.jpg", "frame.jpg")
    assert result.passed is False
