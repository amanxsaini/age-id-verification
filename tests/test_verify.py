import io
from unittest.mock import MagicMock, patch

import pytest

from app import app as flask_app


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def _sample_files():
    id_data = io.BytesIO(b"fake-id-image-bytes")
    video_data = io.BytesIO(b"fake-video-bytes")
    return {
        "id_card": (id_data, "id.jpg"),
        "liveness_video": (video_data, "liveness.webm"),
    }


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"


@patch("app.log_verification")
@patch("app.run_verification")
def test_verify_success(mock_run, mock_log, client):
    mock_result = MagicMock()
    mock_result.success = True
    mock_result.to_dict.return_value = {
        "success": True,
        "dob": "15-03-2000",
        "age": 26,
        "ageVerified": True,
        "idQuality": {"passed": True},
        "selfieQuality": {"passed": True},
        "liveness": {"passed": True, "blinks": 1},
        "faceMatch": {"passed": True, "distance": 0.2},
        "ocr": {"confidence": 90.0},
        "message": "Verified",
    }
    mock_run.return_value = mock_result

    response = client.post("/verify", data=_sample_files(), content_type="multipart/form-data")
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["liveness"]["passed"] is True


@patch("app.log_verification")
def test_verify_missing_files(mock_log, client):
    response = client.post("/verify", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "Missing file" in response.get_json()["error"]


@patch("app.log_verification")
@patch("app.run_verification")
def test_verify_liveness_failure(mock_run, mock_log, client):
    mock_result = MagicMock()
    mock_result.success = False
    mock_result.to_dict.return_value = {
        "success": False,
        "dob": None,
        "age": None,
        "ageVerified": False,
        "idQuality": {"passed": True},
        "selfieQuality": {},
        "liveness": {"passed": False, "blinks": 0, "message": "No blink detected."},
        "ocr": {},
        "message": "No blink detected.",
    }
    mock_run.return_value = mock_result

    response = client.post("/verify", data=_sample_files(), content_type="multipart/form-data")
    assert response.status_code == 422
    assert response.get_json()["liveness"]["passed"] is False
