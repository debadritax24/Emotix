"""Real-time OpenCV webcam emotion detection runner for Emotix."""

from __future__ import annotations

import argparse
import time

from emotix.actions import MoodSessionTracker
from emotix.config import EMOTION_COLORS_BGR
from emotix.predictor import EmotionPredictor


def run_webcam(camera_index: int = 0) -> None:
    """Capture frames from a webcam and overlay real-time emotion predictions."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    predictor = EmotionPredictor()
    tracker = MoodSessionTracker()
    prev_time = time.time()

    print("Emotix live camera started. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            predictions = predictor.predict_frame_bgr(frame)
            for pred in predictions:
                if pred.face is None:
                    continue
                color = EMOTION_COLORS_BGR.get(pred.emotion, (255, 255, 255))
                x, y, w, h = pred.face.x, pred.face.y, pred.face.width, pred.face.height
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"{pred.emotion} ({pred.confidence * 100:.1f}%)"
                cv2.putText(
                    frame,
                    label,
                    (x, max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2,
                )

            if predictions:
                primary = max(predictions, key=lambda p: p.confidence)
                action = tracker.record(primary.emotion, primary.confidence)
                vibe = action["recommended_music"]["vibe"]
                cv2.putText(
                    frame,
                    f"Music Vibe: {vibe}",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (230, 230, 230),
                    2,
                )
                if action["wellness_monitor"]["alert_triggered"]:
                    cv2.putText(
                        frame,
                        "WELLNESS ALERT: Sustained distress detected",
                        (16, 68),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (60, 60, 255),
                        2,
                    )

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Mode: {'CNN' if predictor.is_cnn_loaded else 'Demo'}",
                (16, frame.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 220, 180),
                1,
            )

            cv2.imshow("Emotix - Facial Expression Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Emotix live webcam detector.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index.")
    args = parser.parse_args()
    run_webcam(camera_index=args.camera)


if __name__ == "__main__":
    main()
