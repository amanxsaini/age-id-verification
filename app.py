"""
Flask web server for age verification.

The browser uploads an ID card and a short liveness video. The server saves
both to a temporary folder, runs the full pipeline in core/pipeline/verify.py,
optionally logs the outcome to SQLite, then deletes all temp files.
"""

import shutil
import uuid

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

import config
from core.pipeline.verify import run_verification
from core.storage.log import log_verification

app = Flask(__name__, template_folder="web/templates")
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
app.config["SECRET_KEY"] = config.SECRET_KEY
CORS(app)

config.UPLOAD_FOLDER.mkdir(exist_ok=True)
config.TEMP_FOLDER.mkdir(exist_ok=True)


def _allowed_file(filename: str, allowed: set[str]) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in allowed


@app.route("/health")
def health():
    """Lightweight check for deploy probes and local smoke tests."""
    return jsonify({
        "status": "ok",
        "python": "3.11",
        "faceMatchThreshold": config.MAX_FACE_MATCH_DISTANCE,
    })


@app.route("/")
def index():
    return render_template(
        "index.html",
        countdown_seconds=config.LIVENESS_COUNTDOWN_SECONDS,
        record_seconds=config.LIVENESS_RECORD_SECONDS,
    )


@app.route("/verify", methods=["POST"])
def verify():
    id_card = request.files.get("id_card")
    liveness_video = request.files.get("liveness_video")

    if not id_card or not liveness_video:
        return jsonify({
            "error": "Missing file(s). Upload an ID and record a liveness video."
        }), 400

    if not _allowed_file(id_card.filename, config.ALLOWED_EXTENSIONS):
        return jsonify({"error": "Invalid ID file type. Use JPG, PNG, or PDF."}), 400

    if not _allowed_file(liveness_video.filename, config.ALLOWED_VIDEO_EXTENSIONS):
        return jsonify({"error": "Invalid video type. Use WebM or MP4."}), 400

    session_dir = config.TEMP_FOLDER / str(uuid.uuid4())
    session_dir.mkdir(parents=True, exist_ok=True)

    id_ext = secure_filename(id_card.filename).rsplit(".", 1)[-1].lower()
    id_path = session_dir / f"id.{id_ext}"

    video_ext = secure_filename(liveness_video.filename).rsplit(".", 1)[-1].lower()
    video_path = session_dir / f"{uuid.uuid4()}.{video_ext}"

    result_dict = None
    status_code = 500

    try:
        id_card.save(id_path)
        liveness_video.save(video_path)

        result = run_verification(str(id_path), str(video_path), session_dir)
        result_dict = result.to_dict()
        status_code = 200 if result.success else 422
        if not result.success:
            app.logger.info(
                "Verification failed (422): %s | liveness=%s faceMatch=%s ocr=%s",
                result.message,
                result_dict.get("liveness", {}).get("passed"),
                result_dict.get("faceMatch", {}).get("passed"),
                result_dict.get("ocr", {}).get("dob") is not None,
            )
        return jsonify(result_dict), status_code

    except Exception:
        app.logger.exception("Verification failed")
        return jsonify({"error": "Something went wrong during verification."}), 500

    finally:
        if result_dict is not None and config.ENABLE_VERIFICATION_LOG:
            log_verification(result_dict, status_code)
        shutil.rmtree(session_dir, ignore_errors=True)


if __name__ == "__main__":
    app.run(debug=config.FLASK_DEBUG, port=5000)
