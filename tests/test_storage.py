import sqlite3

import config
from core.storage.log import log_verification


def test_log_verification_writes_row(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(config, "VERIFICATION_LOG_DB", db_path)

    result = {
        "success": True,
        "ageVerified": True,
        "liveness": {"passed": True, "blinks": 2},
        "ocr": {"confidence": 88.5},
        "message": "Verified",
        "idQuality": {"passed": True},
        "selfieQuality": {"passed": True},
    }
    log_verification(result, 200)

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT success, blink_count, ocr_confidence FROM verifications").fetchone()

    assert row == (1, 2, 88.5)
