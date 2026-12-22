"""Face detection and image preprocessing utilities for Emotix."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

from emotix.config import ModelConfig


@dataclass(frozen=True)
class FaceRegion:
    """Bounding box for a detected face in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


class FacePreprocessor:
    """Detects faces and normalizes crops to 48x48 grayscale CNN tensors."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._cascade: Any = None
        self._cv2: Any = None
        self._init_opencv()

    def _init_opencv(self) -> None:
        try:
            import cv2  # type: ignore

            self._cv2 = cv2
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    self._cascade = cascade
        except Exception:
            self._cv2 = None
            self._cascade = None

    @property
    def has_opencv(self) -> bool:
        return self._cv2 is not None and self._cascade is not None

    def detect_faces_bgr(self, frame_bgr: Any) -> list[FaceRegion]:
        """Detect frontal faces in an OpenCV BGR frame."""
        if not self.has_opencv or frame_bgr is None:
            return []
        h, w = frame_bgr.shape[:2]
        # Tightly cropped 48x48 dataset images are already face ROIs;
        # running Haar cascade on tiny images triggers OpenCV getScaleData assertions.
        if min(h, w) < 64:
            return []

        cv2 = self._cv2
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        min_dim = max(30, min(h, w) // 8)
        try:
            detections = self._cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(min_dim, min_dim),
            )
        except cv2.error:
            return []

        return [
            FaceRegion(int(x), int(y), int(bw), int(bh))
            for (x, y, bw, bh) in detections
        ]

    def prepare_face_array(self, frame_bgr: Any, region: FaceRegion) -> Any:
        """Crop, resize, and normalize a face ROI for CNN inference."""
        import numpy as np

        cv2 = self._cv2
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        roi = gray[region.y : region.y + region.height, region.x : region.x + region.width]
        resized = cv2.resize(roi, self.config.image_size, interpolation=cv2.INTER_AREA)
        normalized = resized.astype("float32") / 255.0
        return np.expand_dims(np.expand_dims(normalized, axis=-1), axis=0)

    def load_pil_from_bytes(self, image_bytes: bytes) -> Image.Image:
        """Decode raw image bytes into an RGB PIL Image."""
        image = Image.open(io.BytesIO(image_bytes))
        return ImageOps.exif_transpose(image).convert("RGB")

    def pil_to_grayscale_48x48(self, image: Image.Image) -> Image.Image:
        """Convert a PIL image to a 48x48 grayscale image."""
        gray = ImageOps.grayscale(image)
        return gray.resize(self.config.image_size, Image.Resampling.BILINEAR)
