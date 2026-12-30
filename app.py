"""Flask web server and REST API for the Emotix AI facial-expression console."""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow running `python app.py` directly without installing the package
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

from emotix.actions import MoodSessionTracker
from emotix.config import EMOTION_LABELS
from emotix.database import create_database
from emotix.predictor import EmotionPredictor

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
CORS(app)

predictor = EmotionPredictor()
tracker = MoodSessionTracker()
db = create_database()


class SessionAnalytics:
    """In-memory session analytics built strictly from observed predictions."""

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


session_analytics = SessionAnalytics()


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


@app.get("/")
def index():
    """Render the EMOTIX AI facial-expression console."""
    return render_template(
        "index.html",
        emotions=list(EMOTION_LABELS),
        cnn_loaded=predictor.is_cnn_loaded,
        model_meta=_model_metadata(),
        session_stats=session_analytics.snapshot(),
    )


@app.get("/api/health")
def health():
    """Health, model readiness, and real session telemetry endpoint."""
    meta = _model_metadata()
    return jsonify(
        {
            "status": "ok",
            **meta,
            "session_stats": session_analytics.snapshot(),
        }
    )


@app.post("/api/predict")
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
        save_to_db = request.form.get("save_to_db", "true").lower() == "true" and source == "upload"
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        data_url = payload.get("image_base64", "")
        source = payload.get("source", "camera")
        require_face = bool(payload.get("require_face", False))
        save_to_db = bool(payload.get("save_to_db", False)) and source == "upload"
        if data_url:
            encoded = data_url.split(",", 1)[-1]
            image_bytes = base64.b64decode(encoded)

    if not image_bytes:
        return (
            jsonify(
                {
                    "error": "No image provided. Send multipart 'image' or JSON 'image_base64'."
                }
            ),
            400,
        )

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
                "session_stats": session_analytics.snapshot(),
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
    stats = session_analytics.record(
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
    """Delete all stored uploads from SQLite."""
    removed = db.clear_uploads()
    return jsonify({"status": "cleared", "removed": removed, "count": 0})


@app.post("/api/reset")
def reset_session():
    """Reset in-memory session analytics and tracker state."""
    tracker.reset()
    session_analytics.reset()
    return jsonify({"status": "reset", "session_stats": session_analytics.snapshot()})


if __name__ == "__main__":
    host = os.getenv("EMOTIX_HOST", "0.0.0.0")
    port = int(os.getenv("EMOTIX_PORT", "5000"))
    debug = os.getenv("EMOTIX_DEBUG", "true").lower() == "true"
    app.run(host=host, port=port, debug=debug)
