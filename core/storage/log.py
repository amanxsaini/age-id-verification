"""Optional SQLite audit log for verification outcomes (no PII stored)."""

import json
import sqlite3
from datetime import datetime, timezone

import config


def _ensure_db() -> None:
    config.VERIFICATION_LOG_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(config.VERIFICATION_LOG_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                success INTEGER NOT NULL,
                age_verified INTEGER NOT NULL,
                liveness_passed INTEGER,
                blink_count INTEGER,
                ocr_confidence REAL,
                message TEXT,
                details_json TEXT
            )
            """
        )


def log_verification(result: dict, status_code: int) -> None:
    """
    Persist a summary of each verification attempt.

    We store metrics and status codes — not raw ID images, DOB, or video paths.
    """
    _ensure_db()

    liveness = result.get("liveness") or {}
    ocr = result.get("ocr") or {}

    with sqlite3.connect(config.VERIFICATION_LOG_DB) as conn:
        conn.execute(
            """
            INSERT INTO verifications (
                created_at, success, age_verified, liveness_passed,
                blink_count, ocr_confidence, message, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                1 if result.get("success") else 0,
                1 if result.get("ageVerified") else 0,
                1 if liveness.get("passed") else 0,
                liveness.get("blinks"),
                ocr.get("confidence"),
                result.get("message"),
                json.dumps(
                    {
                        "status_code": status_code,
                        "idQualityPassed": (result.get("idQuality") or {}).get("passed"),
                        "selfieQualityPassed": (result.get("selfieQuality") or {}).get(
                            "passed"
                        ),
                    }
                ),
            ),
        )
