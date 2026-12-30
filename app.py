"""Flask web server and REST API for the EMOTIX AI facial-expression console."""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import secrets
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load environment variables before importing application configuration
load_dotenv()

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flask import Flask, Response, jsonify, render_template, request, session
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from PIL import Image, UnidentifiedImageError
from werkzeug.middleware.proxy_fix import ProxyFix

from emotix.actions import MoodSessionTracker
from emotix.config import EMOTION_LABELS
from emotix.database import create_database
from emotix.predictor import EmotionPredictor

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "GIF"})
MAX_SESSIONS = 512


class SessionAnalytics:
    """In-memory per-browser-session analytics from observed predictions."""

    def __init__(self, max_entries: int = 50) -> None:
        self.counts: dict[str, int] = {label: 0 for label in EMOTION_LABELS}
        self.total_predictions: int = 0
        self.total_confidence: float = 0.0
        self.total_latency_ms: float = 0.0
        self.history: deque[dict[str, Any]] = deque(maxlen=max_entries)

    def record(
        self,
        emotion: str,
        confidence: float,
        mode: str,
        source: str,
        face_detected: bool,
        processing_ms: float,
    ) -> dict[str, Any]:
        if emotion in self.counts:
            self.counts[emotion] += 1
        self.total_predictions += 1
        self.total_confidence += confidence
        self.total_latency_ms += processing_ms

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "expression": emotion,
            "confidence": round(confidence, 4),
            "mode": mode,
            "source": source,
            "face_detected": face_detected,
            "processing_ms": processing_ms,
        }
        self.history.appendleft(entry)
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        avg_conf = (
            round(self.total_confidence / self.total_predictions, 4)
            if self.total_predictions > 0
            else 0.0
        )
        avg_ms = (
            round(self.total_latency_ms / self.total_predictions, 1)
            if self.total_predictions > 0
            else 0.0
        )
        dominant = (
            max(self.counts, key=lambda k: self.counts[k])
            if self.total_predictions > 0
            else None
        )
        return {
            "total_predictions": self.total_predictions,
            "dominant_expression": dominant,
            "avg_confidence": avg_conf,
            "avg_processing_ms": avg_ms,
            "counts": dict(self.counts),
            "recent_sessions": list(self.history),
        }

    def reset(self) -> None:
        self.counts = {label: 0 for label in EMOTION_LABELS}
        self.total_predictions = 0
        self.total_confidence = 0.0
        self.total_latency_ms = 0.0
        self.history.clear()


class SessionStateStore:
    """Thread-safe bounded store isolating analytics and trackers per session."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[SessionAnalytics, MoodSessionTracker]] = (
            OrderedDict()
        )

    def get(self, sid: str) -> tuple[SessionAnalytics, MoodSessionTracker]:
        with self._lock:
            if sid in self._sessions:
                self._sessions.move_to_end(sid)
                return self._sessions[sid]
            pair = (SessionAnalytics(), MoodSessionTracker())
            self._sessions[sid] = pair
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return pair


def _build_flask_app() -> Flask:
    flask_app = Flask(__name__)
    is_prod = os.getenv("EMOTIX_ENV", "").strip().lower() == "production"

    secret_key = os.getenv("SECRET_KEY", "").strip()
    if not secret_key:
        secret_key = secrets.token_hex(32)

    flask_app.config.update(
        SECRET_KEY=secret_key,
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        SEND_FILE_MAX_AGE_DEFAULT=0,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=(
            os.getenv("EMOTIX_SESSION_COOKIE_SECURE", "true" if is_prod else "false")
            .strip()
            .lower()
            == "true"
        ),
    )

    # Trust reverse-proxy headers (Render / Nginx) for client IP and HTTPS scheme
    flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]

    # Restrict CORS to explicitly configured origins; same-origin by default
    raw_origins = os.getenv("EMOTIX_CORS_ORIGINS", "").strip()
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    if allowed_origins:
        CORS(
            flask_app,
            resources={r"/api/*": {"origins": allowed_origins}},
            supports_credentials=True,
        )

    return flask_app


app = _build_flask_app()

rate_storage_uri = (
    os.getenv("EMOTIX_REDIS_URL")
    or os.getenv("REDIS_URL")
    or "memory://"
)
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    storage_uri=rate_storage_uri,
    default_limits=[],
)

predictor = EmotionPredictor()
session_store = SessionStateStore()
db = create_database()


def _get_caller_state() -> tuple[SessionAnalytics, MoodSessionTracker]:
    sid = session.get("sid")
    if not sid:
        sid = uuid.uuid4().hex
        session["sid"] = sid
    return session_store.get(sid)


def _load_training_metrics() -> dict[str, Any] | None:
    """Return real training metrics from disk if present; never fabricate."""
    metrics_path = predictor.model_path.with_suffix(".metrics.json")
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _model_metadata() -> dict[str, Any]:
    return {
        "cnn_loaded": predictor.is_cnn_loaded,
        "mode": "cnn-inference" if predictor.is_cnn_loaded else "demo-heuristic",
        "model_file": predictor.model_path.name,
        "model_exists": predictor.model_path.exists(),
        "input_shape": [
            predictor.config.image_size[0],
            predictor.config.image_size[1],
            predictor.config.channels,
        ],
        "opencv_available": predictor.preprocessor.has_opencv,
        "labels": list(EMOTION_LABELS),
        "training_metrics": _load_training_metrics(),
        "storage_backend": db.backend_name,
        "stored_uploads_count": db.count_uploads(),
    }


def _decode_base64_image(data_url: str) -> bytes:
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("Empty image_base64 payload.")

    raw = data_url.strip()
    if raw.startswith("data:"):
        header, _, body = raw.partition(",")
        if not body or ";base64" not in header.lower():
            raise ValueError("Malformed data URL; expected base64 image data URI.")
        mime_part = header[5:].split(";", 1)[0].strip().lower()
        if not mime_part.startswith("image/"):
            raise ValueError("Unsupported data URL MIME type; expected image/*.")
        encoded = body
    else:
        encoded = raw

    if len(encoded) > (MAX_UPLOAD_BYTES * 4 // 3) + 1024:
        raise ValueError("Encoded image exceeds 10 MB limit.")

    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image encoding.") from exc

    if not decoded:
        raise ValueError("Decoded image is empty.")
    return decoded


def _validate_image_bytes(image_bytes: bytes) -> None:
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds 10 MB maximum size.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(f"Unsupported image format: {img.format}")
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc


@app.errorhandler(413)
def payload_too_large(_err):
    return jsonify({"error": "Request exceeds 10 MB maximum upload size."}), 413


@app.errorhandler(429)
def ratelimit_exceeded(_err):
    return jsonify({"error": "Rate limit exceeded. Maximum 60 requests per minute."}), 429


@app.get("/")
def index():
    """Render the EMOTIX AI facial-expression console."""
    analytics, _ = _get_caller_state()
    return render_template(
        "index.html",
        emotions=list(EMOTION_LABELS),
        cnn_loaded=predictor.is_cnn_loaded,
        model_meta=_model_metadata(),
        session_stats=analytics.snapshot(),
    )


@app.get("/api/health")
def health():
    """Strict model readiness endpoint (503 when CNN is not loaded)."""
    meta = _model_metadata()
    analytics, _ = _get_caller_state()
    is_ready = predictor.is_cnn_loaded
    status_code = 200 if is_ready else 503
    return (
        jsonify(
            {
                "status": "ok" if is_ready else "unavailable",
                **meta,
                "session_stats": analytics.snapshot(),
            }
        ),
        status_code,
    )


@app.post("/api/predict")
@limiter.limit("60 per minute")
def predict():
    """Predict visible facial expression from an uploaded image or base64 frame."""
    image_bytes: bytes | None = None
    source = "upload"
    require_face = False
    save_to_db = False
    filename = "upload.jpg"
    mime_type = "image/jpeg"

    if "image" in request.files:
        uploaded = request.files["image"]
        image_bytes = uploaded.read()
        filename = uploaded.filename or "upload.jpg"
        mime_type = uploaded.mimetype or "image/jpeg"
        source = request.form.get("source", "upload")
        require_face = request.form.get("require_face", "false").lower() == "true"
        # Raw camera frames are never persisted by default
        save_to_db = (
            request.form.get("save_to_db", "true").lower() == "true"
            and source == "upload"
        )
    elif request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body."}), 400
        data_url = payload.get("image_base64", "")
        source = payload.get("source", "camera")
        require_face = bool(payload.get("require_face", False))
        save_to_db = bool(payload.get("save_to_db", False)) and source == "upload"
        if data_url:
            try:
                image_bytes = _decode_base64_image(data_url)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400

    if not image_bytes:
        return (
            jsonify(
                {
                    "error": "No image provided. Send multipart 'image' or JSON 'image_base64'."
                }
            ),
            400,
        )

    try:
        _validate_image_bytes(image_bytes)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    analytics, tracker = _get_caller_state()

    started = time.perf_counter()
    try:
        prediction = predictor.predict_image_bytes(
            image_bytes,
            require_face=require_face,
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to process image: {exc}"}), 400
    processing_ms = round((time.perf_counter() - started) * 1000, 1)

    if prediction is None:
        return jsonify(
            {
                "face_detected": False,
                "prediction": None,
                "processing_ms": processing_ms,
                "message": "No frontal face detected in frame.",
                "session_stats": analytics.snapshot(),
            }
        )

    saved_id: str | None = None
    if save_to_db:
        saved_id = db.save_upload(
            filename=filename,
            mime_type=mime_type,
            image_bytes=image_bytes,
            expression=prediction.emotion,
            confidence=prediction.confidence,
            mode=prediction.mode,
            face_detected=prediction.face_detected,
            processing_ms=processing_ms,
            probabilities=prediction.probabilities,
        )

    actions = tracker.record(prediction.emotion, prediction.confidence)
    stats = analytics.record(
        emotion=prediction.emotion,
        confidence=prediction.confidence,
        mode=prediction.mode,
        source=source,
        face_detected=prediction.face_detected,
        processing_ms=processing_ms,
    )
    return jsonify(
        {
            "face_detected": prediction.face_detected,
            "processing_ms": processing_ms,
            "saved_id": saved_id,
            "prediction": prediction.to_dict(),
            "actions": actions,
            "session_stats": stats,
        }
    )


@app.get("/api/uploads")
def list_uploads():
    """List uploaded images stored in the active database."""
    limit = min(max(int(request.args.get("limit", "24")), 1), 100)
    items = db.list_uploads(limit=limit)
    return jsonify(
        {
            "uploads": items,
            "count": db.count_uploads(),
            "storage_backend": db.backend_name,
        }
    )


@app.get("/api/uploads/<string:record_id>/image")
def get_upload_image(record_id: str):
    """Serve raw image bytes for a stored upload."""
    result = db.get_upload_image(record_id)
    if result is None:
        return jsonify({"error": "Upload not found"}), 404
    raw_bytes, mime = result
    return Response(raw_bytes, mimetype=mime)


@app.delete("/api/uploads/<string:record_id>")
def delete_upload(record_id: str):
    """Delete a stored upload by ID."""
    deleted = db.delete_upload(record_id)
    if not deleted:
        return jsonify({"error": "Upload not found"}), 404
    return jsonify({"status": "deleted", "count": db.count_uploads()})


@app.post("/api/uploads/clear")
def clear_uploads():
    """Delete all stored uploads from the active database."""
    removed = db.clear_uploads()
    return jsonify({"status": "cleared", "removed": removed, "count": 0})


@app.post("/api/reset")
def reset_session():
    """Reset only the caller's session analytics and expression window."""
    analytics, tracker = _get_caller_state()
    tracker.reset()
    analytics.reset()
    return jsonify({"status": "reset", "session_stats": analytics.snapshot()})


if __name__ == "__main__":
    host = os.getenv("EMOTIX_HOST", "0.0.0.0")
    port = int(os.getenv("EMOTIX_PORT", "5000"))
    debug = os.getenv("EMOTIX_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
