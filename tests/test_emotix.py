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


if __name__ == "__main__":
    unittest.main()
