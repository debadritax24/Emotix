"""Unit and integration tests for the EMOTIX package and production server."""

from __future__ import annotations

import base64
import functools
import http.server
import io
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from emotix.actions import MOOD_PLAYLISTS, MoodSessionTracker
from emotix.config import EMOTION_LABELS, ActionConfig, ModelConfig
from emotix.predictor import EmotionPredictor


def _make_sample_png_bytes(width: int = 96, height: int = 96) -> bytes:
    img = Image.new("RGB", (width, height), color=(180, 190, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestEmotixCore(unittest.TestCase):
    def test_emotion_labels_count(self) -> None:
        cfg = ModelConfig()
        self.assertEqual(len(EMOTION_LABELS), 7)
        self.assertEqual(cfg.num_classes, 7)

    def test_demo_predictor_returns_valid_probabilities(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        self.assertFalse(predictor.is_cnn_loaded)

        pred = predictor.predict_image_bytes(_make_sample_png_bytes())
        self.assertIn(pred.emotion, EMOTION_LABELS)
        self.assertEqual(pred.mode, "demo-heuristic")
        self.assertAlmostEqual(sum(pred.probabilities.values()), 1.0, places=4)
        self.assertGreater(pred.confidence, 0.0)

    def test_small_48x48_image_does_not_crash_opencv(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        pred = predictor.predict_image_bytes(_make_sample_png_bytes(48, 48))
        self.assertIn(pred.emotion, EMOTION_LABELS)

    def test_missing_model_without_fallback_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=False)

    def test_production_mode_forbids_fallback_and_fails_loudly(self) -> None:
        orig_env = os.environ.get("EMOTIX_ENV")
        os.environ["EMOTIX_ENV"] = "production"
        try:
            with self.assertRaises(FileNotFoundError):
                EmotionPredictor(model_path=Path("nonexistent.keras"))
            with self.assertRaises(ValueError):
                EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        finally:
            if orig_env is None:
                os.environ.pop("EMOTIX_ENV", None)
            else:
                os.environ["EMOTIX_ENV"] = orig_env

    def test_mood_playlists_cover_all_emotions(self) -> None:
        for label in EMOTION_LABELS:
            self.assertIn(label, MOOD_PLAYLISTS)
            self.assertTrue(len(MOOD_PLAYLISTS[label]["tracks"]) >= 1)

    def test_expression_tracker_is_safe_and_resettable(self) -> None:
        tracker = MoodSessionTracker(ActionConfig(history_window_size=6))
        res = tracker.record("Sad", 0.85)
        self.assertIn("recommended_music", res)
        self.assertIn("expression_window", res)
        self.assertNotIn("wellness_monitor", res)
        self.assertEqual(res["expression_window"]["window_samples"], 1)

        tracker.record("Sad", 0.90)
        res3 = tracker.record("Angry", 0.90)
        self.assertEqual(res3["expression_window"]["window_samples"], 3)
        self.assertEqual(res3["expression_window"]["expression_counts"]["Sad"], 2)

        tracker.reset()
        res_after_reset = tracker.record("Happy", 0.95)
        self.assertEqual(res_after_reset["expression_window"]["window_samples"], 1)

    def test_require_face_returns_none_when_no_face_found(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        if not predictor.preprocessor.has_opencv:
            self.skipTest("OpenCV not installed")
        res = predictor.predict_image_bytes(_make_sample_png_bytes(160, 160), require_face=True)
        self.assertIsNone(res)

    def test_flask_console_routes_health_and_session_isolation(self) -> None:
        import app as app_module

        orig_limiter = app_module.limiter.enabled
        app_module.limiter.enabled = False
        try:
            client_a = app_module.app.test_client()
            client_b = app_module.app.test_client()

            home = client_a.get("/")
            self.assertEqual(home.status_code, 200)
            html = home.get_data(as_text=True)
            for view_id in ["view-overview", "view-live", "view-upload", "view-analytics", "view-settings"]:
                self.assertIn(view_id, html)
            self.assertNotIn("Suicide & Crisis Lifeline", html)

            # Strict health status matches predictor.is_cnn_loaded
            health = client_a.get("/api/health")
            expected_code = 200 if app_module.predictor.is_cnn_loaded else 503
            self.assertEqual(health.status_code, expected_code)

            # Test strict 503 when CNN is unloaded
            orig_predictor = app_module.predictor
            app_module.predictor = EmotionPredictor(
                model_path=Path("nonexistent.keras"), demo_fallback=True
            )
            try:
                degraded = client_a.get("/api/health")
                self.assertEqual(degraded.status_code, 503)
                self.assertEqual(degraded.get_json()["status"], "unavailable")
            finally:
                app_module.predictor = orig_predictor

            # Session isolation: Client A runs an upload prediction; Client B stays at 0
            up_a = client_a.post(
                "/api/predict",
                data={
                    "image": (io.BytesIO(_make_sample_png_bytes(48, 48)), "a.png"),
                    "source": "upload",
                    "save_to_db": "false",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(up_a.status_code, 200)
            self.assertEqual(up_a.get_json()["session_stats"]["total_predictions"], 1)

            health_b = client_b.get("/api/health")
            self.assertEqual(health_b.get_json()["session_stats"]["total_predictions"], 0)

            # Client B predicts once, then Client A resets without affecting Client B
            up_b = client_b.post(
                "/api/predict",
                data={
                    "image": (io.BytesIO(_make_sample_png_bytes(48, 48)), "b.png"),
                    "source": "upload",
                    "save_to_db": "false",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(up_b.status_code, 200)
            self.assertEqual(up_b.get_json()["session_stats"]["total_predictions"], 1)

            reset_a = client_a.post("/api/reset")
            self.assertEqual(reset_a.status_code, 200)
            self.assertEqual(reset_a.get_json()["session_stats"]["total_predictions"], 0)
            self.assertEqual(
                client_b.get("/api/health").get_json()["session_stats"]["total_predictions"],
                1,
            )
        finally:
            app_module.limiter.enabled = orig_limiter

    def test_invalid_base64_and_oversized_upload_rejected(self) -> None:
        import app as app_module

        orig_limiter = app_module.limiter.enabled
        app_module.limiter.enabled = False
        try:
            client = app_module.app.test_client()

            bad_b64 = client.post(
                "/api/predict",
                json={"image_base64": "not!!valid@@base64", "source": "camera"},
            )
            self.assertEqual(bad_b64.status_code, 400)

            bad_mime = client.post(
                "/api/predict",
                json={"image_base64": "data:text/plain;base64,SGVsbG8=", "source": "camera"},
            )
            self.assertEqual(bad_mime.status_code, 400)

            non_image = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(b"plain text not an image"), "bad.png"), "source": "upload"},
                content_type="multipart/form-data",
            )
            self.assertEqual(non_image.status_code, 400)

            oversized = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(b"0" * (10 * 1024 * 1024 + 1024)), "big.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(oversized.status_code, 413)
        finally:
            app_module.limiter.enabled = orig_limiter

    def test_predict_rate_limit_60_per_minute(self) -> None:
        import app as app_module

        app_module.limiter.enabled = True
        app_module.limiter.reset()
        client = app_module.app.test_client()
        b64 = base64.b64encode(_make_sample_png_bytes(48, 48)).decode()

        try:
            for idx in range(60):
                resp = client.post(
                    "/api/predict",
                    json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera"},
                    environ_base={"REMOTE_ADDR": "10.0.0.99"},
                )
                self.assertEqual(resp.status_code, 200, f"Request {idx + 1} failed")

            limited = client.post(
                "/api/predict",
                json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera"},
                environ_base={"REMOTE_ADDR": "10.0.0.99"},
            )
            self.assertEqual(limited.status_code, 429)
        finally:
            app_module.limiter.reset()

    def test_fetch_model_atomic_download_and_sha256_verification(self) -> None:
        from scripts.fetch_model import compute_sha256, fetch_model

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "serve"
            src_dir.mkdir()
            artifact = src_dir / "emotix_cnn.keras"
            with zipfile.ZipFile(artifact, "w") as zf:
                zf.writestr("config.json", '{"model": "test"}')
            expected_sha = compute_sha256(artifact)

            handler = functools.partial(
                http.server.SimpleHTTPRequestHandler,
                directory=str(src_dir),
            )
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                dest = tmp / "out" / "emotix_cnn.keras"
                with self.assertRaises(ValueError):
                    fetch_model(
                        model_url=f"http://127.0.0.1:{port}/emotix_cnn.keras",
                        expected_sha256="0" * 64,
                        output_path=dest,
                    )
                self.assertFalse(dest.exists())

                downloaded = fetch_model(
                    model_url=f"http://127.0.0.1:{port}/emotix_cnn.keras",
                    expected_sha256=expected_sha,
                    output_path=dest,
                )
                self.assertTrue(downloaded.exists())
                self.assertEqual(compute_sha256(downloaded), expected_sha)
            finally:
                server.shutdown()
                server.server_close()

    def test_sqlite_upload_storage_and_routes(self) -> None:
        from emotix.database import EmotixDatabase
        import app as app_module

        orig_limiter = app_module.limiter.enabled
        app_module.limiter.enabled = False
        with tempfile.TemporaryDirectory() as tmpdir:
            test_db = EmotixDatabase(Path(tmpdir) / "test_emotix.db")
            orig_db = app_module.db
            app_module.db = test_db
            try:
                client = app_module.app.test_client()
                sample = _make_sample_png_bytes(48, 48)
                up = client.post(
                    "/api/predict",
                    data={
                        "image": (io.BytesIO(sample), "test_face.png"),
                        "source": "upload",
                        "save_to_db": "true",
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(up.status_code, 200)
                saved_id = up.get_json()["saved_id"]
                self.assertIsNotNone(saved_id)

                # Camera frames must never be saved to DB even if save_to_db is attempted
                b64 = base64.b64encode(sample).decode()
                cam = client.post(
                    "/api/predict",
                    json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera", "save_to_db": True},
                )
                self.assertEqual(cam.status_code, 200)
                self.assertIsNone(cam.get_json()["saved_id"])

                listing = client.get("/api/uploads")
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(listing.get_json()["count"], 1)
                self.assertEqual(listing.get_json()["uploads"][0]["filename"], "test_face.png")

                img_resp = client.get(f"/api/uploads/{saved_id}/image")
                self.assertEqual(img_resp.status_code, 200)
                self.assertEqual(img_resp.data, sample)

                del_resp = client.delete(f"/api/uploads/{saved_id}")
                self.assertEqual(del_resp.status_code, 200)
                self.assertEqual(del_resp.get_json()["count"], 0)
            finally:
                app_module.db = orig_db
                app_module.limiter.enabled = orig_limiter

    def test_mongodb_backend_save_list_get_delete(self) -> None:
        from bson import ObjectId
        from emotix.database import MongoEmotixDatabase

        class _FakeInsertResult:
            def __init__(self, inserted_id: ObjectId) -> None:
                self.inserted_id = inserted_id

        class _FakeDeleteResult:
            def __init__(self, count: int) -> None:
                self.deleted_count = count

        class _FakeCursor:
            def __init__(self, docs: list[dict]) -> None:
                self._docs = docs

            def sort(self, *_args, **_kwargs):
                return self

            def limit(self, n: int):
                return self._docs[:n]

        class _FakeCollection:
            def __init__(self) -> None:
                self.docs: list[dict] = []

            def insert_one(self, doc: dict):
                oid = ObjectId()
                stored = {"_id": oid, **doc}
                self.docs.insert(0, stored)
                return _FakeInsertResult(oid)

            def find(self, _query: dict, projection: dict | None = None):
                out = []
                for d in self.docs:
                    item = dict(d)
                    if projection and projection.get("image_blob") == 0:
                        item.pop("image_blob", None)
                    out.append(item)
                return _FakeCursor(out)

            def find_one(self, query: dict, _projection: dict | None = None):
                for d in self.docs:
                    if d["_id"] == query["_id"]:
                        return d
                return None

            def delete_one(self, query: dict):
                before = len(self.docs)
                self.docs = [d for d in self.docs if d["_id"] != query["_id"]]
                return _FakeDeleteResult(before - len(self.docs))

            def delete_many(self, _query: dict):
                count = len(self.docs)
                self.docs = []
                return _FakeDeleteResult(count)

            def count_documents(self, _query: dict) -> int:
                return len(self.docs)

        mongo_db = MongoEmotixDatabase(collection=_FakeCollection())
        sample = _make_sample_png_bytes(48, 48)
        rec_id = mongo_db.save_upload(
            filename="mongo_face.png",
            mime_type="image/png",
            image_bytes=sample,
            expression="Happy",
            confidence=0.91,
            mode="cnn-inference",
            face_detected=True,
            processing_ms=12.4,
            probabilities={label: 0.1 for label in EMOTION_LABELS},
        )
        self.assertEqual(mongo_db.count_uploads(), 1)
        items = mongo_db.list_uploads()
        self.assertEqual(items[0]["id"], rec_id)
        self.assertEqual(items[0]["filename"], "mongo_face.png")

        fetched = mongo_db.get_upload_image(rec_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched[0], sample)
        self.assertTrue(mongo_db.delete_upload(rec_id))
        self.assertEqual(mongo_db.count_uploads(), 0)


if __name__ == "__main__":
    unittest.main()
