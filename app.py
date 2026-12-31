"""Flask web server and REST API entry point for the EMOTIX facial-expression workbench."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv

# Load local .env automatically outside pytest/test runs before configuring modules
if not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("EMOTIX_ENV", "").strip().lower() != "test":
    load_dotenv()

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import redis as redis_lib
from flask import Flask, Response, jsonify, make_response, render_template, request, session
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix

from emotix.actions import MoodSessionTracker
from emotix.config import EMOTION_LABELS
from emotix.database import EmotixDatabase, MongoEmotixDatabase, create_database
from emotix.predictor import EmotionPredictor
from emotix.security import (
    CONTENT_SECURITY_POLICY,
    FORMAT_TO_MIME,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_WIDTH,
    MAX_UPLOAD_BYTES,
    configure_redis,
    decode_base64_image,
    parse_api_tokens,
    sanitize_upload_filename,
    validate_image_bytes,
)
from emotix.session import MAX_SESSIONS, SessionAnalytics, SessionStateStore

__all__ = [
    "CONTENT_SECURITY_POLICY",
    "MAX_IMAGE_HEIGHT",
    "MAX_IMAGE_PIXELS",
    "MAX_IMAGE_WIDTH",
    "MAX_SESSIONS",
    "MAX_UPLOAD_BYTES",
    "SessionAnalytics",
    "SessionStateStore",
    "create_app",
]


def create_app() -> Flask:
    """Create and configure the EMOTIX Flask application."""
    flask_app = Flask(__name__)
    is_prod = os.getenv("EMOTIX_ENV", "").strip().lower() == "production"

    secret_key = os.getenv("SECRET_KEY", "").strip()
    if is_prod and not secret_key:
        raise RuntimeError("SECRET_KEY must be set when EMOTIX_ENV=production.")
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

    flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]

    raw_origins = os.getenv("EMOTIX_CORS_ORIGINS", "").strip()
    allowed_origins = [o.strip().rstrip("/").lower() for o in raw_origins.split(",") if o.strip()]
    if allowed_origins:
        CORS(
            flask_app,
            resources={r"/api/*": {"origins": allowed_origins}},
            supports_credentials=True,
        )

    rate_storage_uri, redis_client = configure_redis(is_prod)
    limiter_storage_options = (
        {"socket_connect_timeout": 2, "socket_timeout": 2}
        if rate_storage_uri.startswith(("redis://", "rediss://"))
        else {}
    )
    limiter = Limiter(
        key_func=get_remote_address,
        app=flask_app,
        storage_uri=rate_storage_uri,
        storage_options=limiter_storage_options,
        default_limits=[],
    )

    upload_db_enabled = (
        os.getenv("EMOTIX_ENABLE_UPLOAD_DB", "false").strip().lower() == "true"
    )
    db_backend_env = os.getenv("EMOTIX_DB_BACKEND", "").strip().lower()
    if is_prod and db_backend_env == "sqlite":
        raise RuntimeError("SQLite backend is not allowed in production mode.")

    db: EmotixDatabase | MongoEmotixDatabase | None = None
    if upload_db_enabled:
        db = create_database()
        if db is None:
            raise RuntimeError(
                "EMOTIX_DB_BACKEND cannot be 'disabled' when EMOTIX_ENABLE_UPLOAD_DB=true."
            )

    api_tokens = parse_api_tokens(os.getenv("EMOTIX_API_TOKENS", ""))
    if is_prod and upload_db_enabled and not api_tokens:
        raise RuntimeError(
            "EMOTIX_API_TOKENS must be set when EMOTIX_ENABLE_UPLOAD_DB=true in production."
        )

    predictor = EmotionPredictor()
    session_store = SessionStateStore()

    flask_app.extensions["emotix"] = {
        "predictor": predictor,
        "session_store": session_store,
        "limiter": limiter,
        "redis_client": redis_client,
        "upload_db_enabled": upload_db_enabled,
        "db": db,
        "api_tokens": api_tokens,
    }

    def _ext() -> dict[str, Any]:
        return flask_app.extensions["emotix"]

    def _get_caller_state() -> tuple[SessionAnalytics, MoodSessionTracker]:
        sid = session.get("sid")
        if not sid:
            sid = uuid.uuid4().hex
            session["sid"] = sid
        return _ext()["session_store"].get(sid)

    def _authenticate_upload_user() -> str | None:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return None
        supplied = auth_header[7:].strip()
        if not supplied:
            return None
        tokens: dict[str, str] = _ext()["api_tokens"]
        for valid_token, user_id in tokens.items():
            if hmac.compare_digest(supplied, valid_token):
                return user_id
        return None

    def _parse_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in {"true", "1", "yes", "on"}:
                return True
            if norm in {"false", "0", "no", "off", ""}:
                return False
        if isinstance(value, (int, float)):
            return bool(value)
        return default

    def _load_training_metrics(active_predictor: EmotionPredictor) -> dict[str, Any] | None:
        metrics_path = active_predictor.model_path.with_suffix(".metrics.json")
        if not metrics_path.exists():
            return None
        try:
            loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else None
        except Exception:
            return None

    def _model_metadata() -> dict[str, Any]:
        ext = _ext()
        active_predictor: EmotionPredictor = ext["predictor"]
        active_db = ext["db"]
        return {
            "cnn_loaded": active_predictor.is_cnn_loaded,
            "mode": "cnn-inference" if active_predictor.is_cnn_loaded else "demo-heuristic",
            "model_file": active_predictor.model_path.name,
            "model_exists": active_predictor.model_path.exists(),
            "input_shape": [
                active_predictor.config.image_size[0],
                active_predictor.config.image_size[1],
                active_predictor.config.channels,
            ],
            "opencv_available": active_predictor.preprocessor.has_opencv,
            "labels": list(EMOTION_LABELS),
            "training_metrics": _load_training_metrics(active_predictor),
            "upload_db_enabled": ext["upload_db_enabled"],
            "storage_backend": active_db.backend_name if active_db is not None else "disabled",
        }

    @flask_app.before_request
    def enforce_same_origin_mutations():
        """Block untrusted cross-origin state-changing API requests before handlers run."""
        if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return None
        if not request.path.startswith("/api/"):
            return None

        same_origin = request.host_url.rstrip("/").lower()
        origin = (request.headers.get("Origin") or "").strip().rstrip("/").lower()
        if origin:
            if origin == same_origin or origin in allowed_origins:
                return None
            return jsonify({"error": "Cross-origin state-changing request rejected."}), 403

        sec_fetch_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            referer = (request.headers.get("Referer") or "").strip()
            parsed_ref = urlparse(referer)
            ref_origin = (
                f"{parsed_ref.scheme}://{parsed_ref.netloc}".lower()
                if parsed_ref.scheme and parsed_ref.netloc
                else ""
            )
            if not ref_origin or (ref_origin != same_origin and ref_origin not in allowed_origins):
                return jsonify({"error": "Cross-origin state-changing request rejected."}), 403
        return None

    @flask_app.after_request
    def apply_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if request.path.startswith(("/api/predict", "/api/uploads", "/api/reset")):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    @flask_app.errorhandler(413)
    def payload_too_large(_err):
        return jsonify({"error": "Request exceeds 10 MB maximum upload size."}), 413

    @flask_app.errorhandler(429)
    def ratelimit_exceeded(_err):
        return jsonify({"error": "Rate limit exceeded. Maximum 60 requests per minute."}), 429

    @flask_app.errorhandler(redis_lib.exceptions.RedisError)
    def redis_unavailable(_err):
        resp = make_response(
            jsonify({"error": "Rate limiter backend unavailable. Please retry shortly."}),
            503,
        )
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp

    @flask_app.get("/")
    def index():
        """Render the EMOTIX facial-expression workbench without allocating session state."""
        ext = _ext()
        existing = ext["session_store"].peek(session.get("sid"))
        stats = existing[0].snapshot() if existing is not None else SessionAnalytics().snapshot()
        return render_template(
            "index.html",
            emotions=list(EMOTION_LABELS),
            cnn_loaded=ext["predictor"].is_cnn_loaded,
            model_meta=_model_metadata(),
            session_stats=stats,
        )

    @flask_app.get("/api/health")
    def health():
        """Read-only readiness check for CNN, database, and Redis without session mutation."""
        ext = _ext()
        active_predictor: EmotionPredictor = ext["predictor"]
        active_db = ext["db"]
        active_redis = ext["redis_client"]

        cnn_ok = active_predictor.is_cnn_loaded
        db_required = active_db is not None
        db_ok = active_db.ping() if active_db is not None else True

        redis_required = active_redis is not None
        redis_ok = True
        if active_redis is not None:
            try:
                redis_ok = bool(active_redis.ping())
            except Exception:
                redis_ok = False

        all_ready = cnn_ok and db_ok and redis_ok
        meta = _model_metadata()
        return (
            jsonify(
                {
                    "status": "ok" if all_ready else "unavailable",
                    **meta,
                    "checks": {
                        "cnn": cnn_ok,
                        "database": {
                            "required": db_required,
                            "backend": active_db.backend_name if active_db is not None else "disabled",
                            "ok": db_ok,
                        },
                        "redis": {
                            "required": redis_required,
                            "ok": redis_ok,
                        },
                    },
                }
            ),
            200 if all_ready else 503,
        )

    @flask_app.post("/api/predict")
    @limiter.limit("60 per minute")
    def predict():
        """Predict visible facial expression from an uploaded image or base64 frame."""
        ext = _ext()
        image_bytes: bytes | None = None
        source = "upload"
        require_face = False
        save_to_db = False
        filename = "upload.jpg"

        if "image" in request.files:
            uploaded = request.files["image"]
            image_bytes = uploaded.read()
            filename = sanitize_upload_filename(uploaded.filename)
            raw_source = request.form.get("source", "upload")
            source = raw_source if raw_source in {"upload", "camera"} else "upload"
            require_face = request.form.get("require_face", "false").lower() == "true"
            save_to_db = (
                ext["upload_db_enabled"]
                and request.form.get("save_to_db", "false").lower() == "true"
                and source == "upload"
            )
        elif request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify({"error": "Invalid JSON body."}), 400
            data_url = payload.get("image_base64", "")
            raw_source = payload.get("source", "camera")
            source = (
                raw_source
                if isinstance(raw_source, str) and raw_source in {"upload", "camera"}
                else "camera"
            )
            require_face = _parse_bool(payload.get("require_face", False))
            save_to_db = (
                ext["upload_db_enabled"]
                and _parse_bool(payload.get("save_to_db", False))
                and source == "upload"
            )
            if data_url:
                try:
                    image_bytes = decode_base64_image(data_url)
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
            validated_mime = validate_image_bytes(image_bytes)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        owner_id: str | None = None
        if save_to_db:
            owner_id = _authenticate_upload_user()
            if owner_id is None:
                return jsonify({"error": "Authentication required to store uploaded images."}), 401

        analytics, tracker = _get_caller_state()
        active_predictor: EmotionPredictor = ext["predictor"]

        started = time.perf_counter()
        try:
            prediction = active_predictor.predict_image_bytes(
                image_bytes,
                require_face=require_face,
            )
        except Exception as exc:
            flask_app.logger.warning("Prediction processing error: %s", exc)
            return jsonify({"error": "Failed to decode or process image."}), 400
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
        if save_to_db and owner_id is not None and ext["db"] is not None:
            saved_id = ext["db"].save_upload(
                owner_id=owner_id,
                filename=filename,
                mime_type=validated_mime,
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

    @flask_app.get("/api/uploads")
    @limiter.limit("60 per minute")
    def list_uploads():
        """List uploaded images owned by the authenticated user."""
        ext = _ext()
        if not ext["upload_db_enabled"] or ext["db"] is None:
            return jsonify({"error": "Upload storage is disabled."}), 404
        owner_id = _authenticate_upload_user()
        if owner_id is None:
            return jsonify({"error": "Authentication required."}), 401

        raw_limit = request.args.get("limit", "24")
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid limit parameter; expected positive integer."}), 400
        if limit <= 0:
            return jsonify({"error": "Invalid limit parameter; expected positive integer."}), 400
        limit = min(limit, 100)

        items = ext["db"].list_uploads(owner_id=owner_id, limit=limit)
        return jsonify(
            {
                "uploads": items,
                "count": ext["db"].count_uploads(owner_id=owner_id),
                "storage_backend": ext["db"].backend_name,
            }
        )

    @flask_app.get("/api/uploads/<string:record_id>/image")
    @limiter.limit("60 per minute")
    def get_upload_image(record_id: str):
        """Serve raw image bytes only if owned by the authenticated user."""
        ext = _ext()
        if not ext["upload_db_enabled"] or ext["db"] is None:
            return jsonify({"error": "Upload storage is disabled."}), 404
        owner_id = _authenticate_upload_user()
        if owner_id is None:
            return jsonify({"error": "Authentication required."}), 401

        result = ext["db"].get_upload_image(record_id, owner_id=owner_id)
        if result is None:
            return jsonify({"error": "Upload not found"}), 404
        raw_bytes, mime = result
        safe_mime = mime if mime in FORMAT_TO_MIME.values() else "application/octet-stream"
        resp = Response(raw_bytes, mimetype=safe_mime)
        resp.headers["Content-Disposition"] = "inline"
        return resp

    @flask_app.delete("/api/uploads/<string:record_id>")
    @limiter.limit("60 per minute")
    def delete_upload(record_id: str):
        """Delete a stored upload only if owned by the authenticated user."""
        ext = _ext()
        if not ext["upload_db_enabled"] or ext["db"] is None:
            return jsonify({"error": "Upload storage is disabled."}), 404
        owner_id = _authenticate_upload_user()
        if owner_id is None:
            return jsonify({"error": "Authentication required."}), 401

        deleted = ext["db"].delete_upload(record_id, owner_id=owner_id)
        if not deleted:
            return jsonify({"error": "Upload not found"}), 404
        return jsonify(
            {
                "status": "deleted",
                "count": ext["db"].count_uploads(owner_id=owner_id),
            }
        )

    @flask_app.post("/api/uploads/clear")
    @limiter.limit("60 per minute")
    def clear_uploads():
        """Delete all stored uploads owned by the authenticated user."""
        ext = _ext()
        if not ext["upload_db_enabled"] or ext["db"] is None:
            return jsonify({"error": "Upload storage is disabled."}), 404
        owner_id = _authenticate_upload_user()
        if owner_id is None:
            return jsonify({"error": "Authentication required."}), 401

        removed = ext["db"].clear_uploads(owner_id=owner_id)
        return jsonify({"status": "cleared", "removed": removed, "count": 0})

    @flask_app.post("/api/reset")
    @limiter.limit("60 per minute")
    def reset_session():
        """Reset only the caller's session analytics and expression window."""
        existing = _ext()["session_store"].peek(session.get("sid"))
        if existing is None:
            return jsonify({"status": "reset", "session_stats": SessionAnalytics().snapshot()})
        analytics, tracker = existing
        tracker.reset()
        analytics.reset()
        return jsonify({"status": "reset", "session_stats": analytics.snapshot()})

    return flask_app


app: Flask | None = None
predictor: Any = None
limiter: Any = None
db: Any = None
session_store: Any = None

if not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("EMOTIX_ENV", "").strip().lower() != "test":
    app = create_app()
    _ext = app.extensions["emotix"]
    predictor = _ext["predictor"]
    limiter = _ext["limiter"]
    db = _ext["db"]
    session_store = _ext["session_store"]


if __name__ == "__main__":
    if app is None:
        app = create_app()
    host = os.getenv("EMOTIX_HOST", "0.0.0.0")
    port = int(os.getenv("EMOTIX_PORT", "5000"))
    debug = os.getenv("EMOTIX_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
