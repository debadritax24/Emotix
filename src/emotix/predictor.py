"""Unified emotion prediction interface supporting CNN inference and demo fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from emotix.config import EMOTION_EMOJIS, EMOTION_LABELS, ModelConfig
from emotix.preprocessing import FacePreprocessor, FaceRegion


@dataclass
class EmotionPrediction:
    """Structured output for a single detected face or uploaded image."""

    emotion: str
    confidence: float
    emoji: str
    probabilities: dict[str, float]
    face: FaceRegion | None
    mode: str
    face_detected: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "emotion": self.emotion,
            "confidence": round(self.confidence, 4),
            "emoji": self.emoji,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "face": self.face.to_dict() if self.face else None,
            "mode": self.mode,
            "face_detected": self.face_detected,
        }


class EmotionPredictor:
    """Loads the trained Emotix CNN or falls back to a deterministic demo heuristic."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        config: ModelConfig | None = None,
        demo_fallback: bool | None = None,
    ) -> None:
        self.config = config or ModelConfig()
        env_model_path = os.getenv("EMOTIX_MODEL_PATH", "").strip()
        if model_path is not None:
            self.model_path = Path(model_path)
        elif env_model_path:
            self.model_path = Path(env_model_path)
        else:
            self.model_path = self.config.default_model_path
        self.is_production = os.getenv("EMOTIX_ENV", "").strip().lower() == "production"
        if demo_fallback is None:
            if self.is_production:
                demo_fallback = False
            else:
                demo_fallback = os.getenv("EMOTIX_DEMO_FALLBACK", "true").lower() == "true"
        elif self.is_production and demo_fallback:
            raise ValueError(
                "EMOTIX_DEMO_FALLBACK cannot be enabled when EMOTIX_ENV=production."
            )
        self.demo_fallback = demo_fallback
        self.preprocessor = FacePreprocessor(self.config)
        self._model: Any = None
        self._load_model()

    @property
    def is_cnn_loaded(self) -> bool:
        return self._model is not None

    def _load_model(self) -> None:
        candidate_paths = [self.model_path]
        if not self.is_production:
            legacy_h5 = self.model_path.parent / "CNN_model.h5"
            if legacy_h5 != self.model_path:
                candidate_paths.append(legacy_h5)

        resolved_path = next((p for p in candidate_paths if p.exists()), None)
        if resolved_path is None:
            if not self.demo_fallback:
                raise FileNotFoundError(
                    f"Trained CNN model not found at {self.model_path}. "
                    "Set EMOTIX_MODEL_URL/EMOTIX_MODEL_SHA256 or train a model first."
                )
            return

        # In production, enforce SHA-256 verification on the model artifact when configured
        expected_sha = os.getenv("EMOTIX_MODEL_SHA256", "").strip().lower()
        if self.is_production and expected_sha:
            import hashlib

            digest = hashlib.sha256()
            with resolved_path.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
            actual_sha = digest.hexdigest().lower()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Model SHA-256 mismatch at {resolved_path}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        try:
            import gc
            import numpy as np
            import tensorflow as tf

            self._model = tf.keras.models.load_model(resolved_path, compile=False)
            self.model_path = resolved_path
            # Warm up graph once so first live frame has no tracing lag
            dummy = np.zeros((1, *self.config.image_size, self.config.channels), dtype="float32")
            self._model(dummy, training=False)
            gc.collect()
        except Exception as exc:
            self._model = None
            if not self.demo_fallback:
                raise RuntimeError(
                    f"Failed to load CNN model from {resolved_path}: {exc}"
                ) from exc

    def _infer_batch(self, batch_tensor: Any) -> Any:
        """Run low-overhead direct forward pass instead of Keras .predict()."""
        return self._model(batch_tensor, training=False).numpy()

    def predict_frame_bgr(self, frame_bgr: Any) -> list[EmotionPrediction]:
        """Detect faces in an OpenCV BGR frame and predict emotions for each face."""
        faces = self.preprocessor.detect_faces_bgr(frame_bgr)
        if not faces:
            return []

        results: list[EmotionPrediction] = []
        if self.is_cnn_loaded:
            import numpy as np

            tensors = [self.preprocessor.prepare_face_array(frame_bgr, r) for r in faces]
            batch = np.concatenate(tensors, axis=0)
            batch_probs = self._infer_batch(batch)
            for region, raw_probs in zip(faces, batch_probs):
                probs = {
                    label: float(raw_probs[idx])
                    for idx, label in enumerate(EMOTION_LABELS)
                }
                results.append(self._build_prediction(probs, region, "cnn-inference"))
            return results

        cv2 = self.preprocessor._cv2
        for region in faces:
            roi_bgr = frame_bgr[
                region.y : region.y + region.height,
                region.x : region.x + region.width,
            ]
            rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            probs = self._heuristic_probabilities(pil_img)
            results.append(self._build_prediction(probs, region, "demo-heuristic"))
        return results

    def predict_image_bytes(
        self,
        image_bytes: bytes,
        require_face: bool = False,
    ) -> EmotionPrediction | None:
        """Predict facial expression from image bytes (PNG/JPEG/WebP).

        When ``require_face`` is True (e.g. live camera frames) and the image is
        at least 64px on each side with OpenCV enabled, returns ``None`` if no
        frontal face is detected instead of scoring the empty background.
        """
        pil_image = self.preprocessor.load_pil_from_bytes(image_bytes)
        face_detected = True

        if self.preprocessor.has_opencv:
            import numpy as np

            cv2 = self._cv2_module()
            rgb = np.array(pil_image)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            if min(h, w) >= 64:
                frame_preds = self.predict_frame_bgr(bgr)
                if frame_preds:
                    return max(
                        frame_preds,
                        key=lambda p: (p.face.width * p.face.height) if p.face else 0,
                    )
                if require_face:
                    return None
                face_detected = False

        if self.is_cnn_loaded:
            import numpy as np

            gray_48 = self.preprocessor.pil_to_grayscale_48x48(pil_image)
            arr = np.asarray(gray_48, dtype="float32") / 255.0
            tensor = np.expand_dims(np.expand_dims(arr, axis=-1), axis=0)
            raw_probs = self._infer_batch(tensor)[0]
            probs = {
                label: float(raw_probs[idx])
                for idx, label in enumerate(EMOTION_LABELS)
            }
            mode = "cnn-inference"
        else:
            probs = self._heuristic_probabilities(pil_image)
            mode = "demo-heuristic"

        w, h = pil_image.size
        return self._build_prediction(
            probs,
            FaceRegion(0, 0, w, h),
            mode,
            face_detected=face_detected,
        )

    def _cv2_module(self) -> Any:
        return self.preprocessor._cv2

    def _build_prediction(
        self,
        probs: dict[str, float],
        region: FaceRegion | None,
        mode: str,
        face_detected: bool = True,
    ) -> EmotionPrediction:
        import math

        clean_probs = {
            k: (float(v) if math.isfinite(float(v)) else 0.0)
            for k, v in probs.items()
        }
        dominant = max(clean_probs, key=lambda k: clean_probs[k])
        return EmotionPrediction(
            emotion=dominant,
            confidence=clean_probs[dominant],
            emoji=EMOTION_EMOJIS.get(dominant, "🙂"),
            probabilities=clean_probs,
            face=region,
            mode=mode,
            face_detected=face_detected,
        )

    def _heuristic_probabilities(self, image: Image.Image) -> dict[str, float]:
        """Lightweight deterministic fallback when CNN weights are not yet trained.

        Uses global brightness, contrast, and upper-vs-lower facial luminance ratios
        on a 48x48 grayscale crop so the UI and API remain testable without GPU/weights.
        """
        gray = self.preprocessor.pil_to_grayscale_48x48(image)
        pixels = list(
            gray.get_flattened_data()
            if hasattr(gray, "get_flattened_data")
            else gray.getdata()
        )
        n = len(pixels) or 1
        mean_val = sum(pixels) / n
        variance = sum((p - mean_val) ** 2 for p in pixels) / n
        std_val = variance**0.5

        mid = n // 2
        upper_mean = sum(pixels[:mid]) / max(mid, 1)
        lower_mean = sum(pixels[mid:]) / max(n - mid, 1)
        smile_contrast = (lower_mean - upper_mean) / 255.0

        # Score each emotion smoothly from simple normalized visual cues
        raw_scores = {
            "Happy": max(0.05, 0.35 + smile_contrast * 1.4 + (mean_val / 255.0) * 0.25),
            "Neutral": max(0.05, 0.38 - abs(smile_contrast) * 0.6),
            "Sad": max(0.05, 0.28 - smile_contrast * 1.1 + (1.0 - mean_val / 255.0) * 0.2),
            "Surprise": max(0.05, 0.15 + (std_val / 128.0) * 0.35),
            "Angry": max(0.05, 0.14 + (std_val / 128.0) * 0.2 - smile_contrast * 0.4),
            "Fear": max(0.05, 0.12 + (std_val / 128.0) * 0.18),
            "Disgust": max(0.05, 0.08 + abs(smile_contrast) * 0.15),
        }
        total = sum(raw_scores.values())
        return {label: raw_scores[label] / total for label in EMOTION_LABELS}
