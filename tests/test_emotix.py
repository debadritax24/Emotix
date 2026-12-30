"""Unit tests for the Emotix emotion recognition package."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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

    def test_mood_playlists_cover_all_emotions(self) -> None:
        for label in EMOTION_LABELS:
            self.assertIn(label, MOOD_PLAYLISTS)
            self.assertTrue(len(MOOD_PLAYLISTS[label]["tracks"]) >= 1)

    def test_wellness_monitor_triggers_on_sustained_distress(self) -> None:
        tracker = MoodSessionTracker(
            ActionConfig(distress_window_size=6, distress_ratio_threshold=0.7)
        )
        # First 2 distress samples should not trigger yet (below min window threshold of 3)
        res1 = tracker.record("Sad", 0.85)
        self.assertFalse(res1["wellness_monitor"]["alert_triggered"])

        tracker.record("Fear", 0.80)
        res3 = tracker.record("Angry", 0.90)
        self.assertTrue(res3["wellness_monitor"]["alert_triggered"])
        self.assertIsNotNone(res3["wellness_monitor"]["support"])

        tracker.reset()
        res_after_reset = tracker.record("Happy", 0.95)
        self.assertFalse(res_after_reset["wellness_monitor"]["alert_triggered"])
        self.assertEqual(res_after_reset["wellness_monitor"]["window_samples"], 1)

    def test_require_face_returns_none_when_no_face_found(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        if not predictor.preprocessor.has_opencv:
            self.skipTest("OpenCV not installed")
        res = predictor.predict_image_bytes(_make_sample_png_bytes(160, 160), require_face=True)
        self.assertIsNone(res)

    def test_flask_console_routes_and_session_analytics(self) -> None:
        root_dir = Path(__file__).resolve().parents[1]
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))
        from app import app

        client = app.test_client()
        client.post("/api/reset")

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        html = home.get_data(as_text=True)
        for view_id in ["view-overview", "view-live", "view-upload", "view-analytics", "view-settings"]:
            self.assertIn(view_id, html)
        self.assertNotIn("Suicide & Crisis Lifeline", html)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        health_json = health.get_json()
        self.assertEqual(health_json["status"], "ok")
        self.assertEqual(health_json["session_stats"]["total_predictions"], 0)

        # Blank 160x160 camera frame with require_face=True should not inflate analytics
        import base64

        b64 = base64.b64encode(_make_sample_png_bytes(160, 160)).decode()
        no_face = client.post(
            "/api/predict",
            json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera", "require_face": True},
        )
        self.assertEqual(no_face.status_code, 200)
        no_face_json = no_face.get_json()
        self.assertFalse(no_face_json["face_detected"])
        self.assertIsNone(no_face_json["prediction"])
        self.assertEqual(no_face_json["session_stats"]["total_predictions"], 0)

        # 48x48 upload should run prediction and update real session stats
        upload = client.post(
            "/api/predict",
            data={"image": (io.BytesIO(_make_sample_png_bytes(48, 48)), "face.png"), "source": "upload"},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 200)
        up_json = upload.get_json()
        self.assertIn(up_json["prediction"]["emotion"], EMOTION_LABELS)
        self.assertEqual(up_json["session_stats"]["total_predictions"], 1)

        reset = client.post("/api/reset")
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(reset.get_json()["session_stats"]["total_predictions"], 0)

    def test_sqlite_upload_storage_and_routes(self) -> None:
        import tempfile
        from emotix.database import EmotixDatabase
        import app as app_module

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
