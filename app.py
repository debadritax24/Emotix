"""Flask web server and REST API for the Emotix hackathon dashboard."""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

# Allow running `python app.py` directly without installing the package
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from emotix.actions import MOOD_PLAYLISTS, MoodSessionTracker, WELLNESS_SUPPORT_RESOURCES
from emotix.config import EMOTION_LABELS
from emotix.predictor import EmotionPredictor

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
CORS(app)

predictor = EmotionPredictor()
tracker = MoodSessionTracker()


@app.get("/")
def index():
    """Render the interactive Emotix dashboard."""
    return render_template(
        "index.html",
        emotions=list(EMOTION_LABELS),
        cnn_loaded=predictor.is_cnn_loaded,
        default_music=MOOD_PLAYLISTS["Neutral"],
        support_resources=WELLNESS_SUPPORT_RESOURCES,
    )


@app.get("/api/health")
def health():
    """Health and model readiness endpoint."""
    return jsonify(
        {
            "status": "ok",
            "cnn_loaded": predictor.is_cnn_loaded,
            "mode": "cnn-inference" if predictor.is_cnn_loaded else "demo-heuristic",
            "labels": list(EMOTION_LABELS),
        }
    )


@app.post("/api/predict")
def predict():
    """Predict facial emotion from an uploaded image file or base64 data URL."""
    image_bytes: bytes | None = None

    if "image" in request.files:
        image_bytes = request.files["image"].read()
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        data_url = payload.get("image_base64", "")
        if data_url:
            encoded = data_url.split(",", 1)[-1]
            image_bytes = base64.b64decode(encoded)

    if not image_bytes:
        return jsonify({"error": "No image provided. Send multipart 'image' or JSON 'image_base64'."}), 400

    try:
        prediction = predictor.predict_image_bytes(image_bytes)
    except Exception as exc:
        return jsonify({"error": f"Failed to process image: {exc}"}), 400

    actions = tracker.record(prediction.emotion, prediction.confidence)
    return jsonify(
        {
            "prediction": prediction.to_dict(),
            "actions": actions,
        }
    )


@app.post("/api/reset")
def reset_session():
    """Reset the sliding-window wellness monitor."""
    tracker.reset()
    return jsonify({"status": "reset"})


if __name__ == "__main__":
    host = os.getenv("EMOTIX_HOST", "0.0.0.0")
    port = int(os.getenv("EMOTIX_PORT", "5000"))
    debug = os.getenv("EMOTIX_DEBUG", "true").lower() == "true"
    app.run(host=host, port=port, debug=debug)
