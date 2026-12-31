"""Face detection and image preprocessing utilities for Emotix."""

from __future__ import annotations

import io
import threading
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
        self._cascades: list[tuple[Any, int]] = []
        self._profile_cascade: Any = None
        self._cv2: Any = None
        self._detect_lock = threading.Lock()
        self._init_opencv()

    def _init_opencv(self) -> None:
        try:
            import cv2  # type: ignore

            self._cv2 = cv2
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
                base = cv2.data.haarcascades
                for fname, min_neighbors in (
                    ("haarcascade_frontalface_default.xml", 4),
                    ("haarcascade_frontalface_alt2.xml", 3),
                ):
                    c = cv2.CascadeClassifier(base + fname)
                    if not c.empty():
                        self._cascades.append((c, min_neighbors))
                if self._cascades:
                    self._cascade = self._cascades[0][0]

                prof = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
                if not prof.empty():
                    self._profile_cascade = prof
        except Exception:
            self._cv2 = None
            self._cascade = None
            self._cascades = []
            self._profile_cascade = None

    @property
    def has_opencv(self) -> bool:
        return self._cv2 is not None and len(self._cascades) > 0

    def detect_faces_bgr(self, frame_bgr: Any) -> list[FaceRegion]:
        """Detect frontal and profile faces in an OpenCV BGR frame."""
        if not self.has_opencv or frame_bgr is None:
            return []
        h, w = frame_bgr.shape[:2]
        # Tightly cropped 48x48 dataset images are already face ROIs;
        # running Haar cascade on tiny images triggers OpenCV getScaleData assertions.
        if min(h, w) < 64:
            return []

        cv2 = self._cv2
        max_dim = max(h, w)
        scale = 480.0 / max_dim if max_dim > 480 else 1.0
        if scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                (max(64, int(w * scale)), max(64, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr

        sh, sw = small.shape[:2]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        min_dim = max(24, min(sh, sw) // 10)

        detections: Any = ()
        with self._detect_lock:
            for cascade, min_neighbors in self._cascades:
                try:
                    detections = cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=min_neighbors,
                        minSize=(min_dim, min_dim),
                    )
                except cv2.error:
                    detections = ()
                if len(detections) > 0:
                    break

            # Fallback to profile face detection (normal + horizontally flipped)
            if len(detections) == 0 and self._profile_cascade is not None:
                try:
                    detections = self._profile_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=3,
                        minSize=(min_dim, min_dim),
                    )
                    if len(detections) == 0:
                        flipped = cv2.flip(gray, 1)
                        f_det = self._profile_cascade.detectMultiScale(
                            flipped,
                            scaleFactor=1.1,
                            minNeighbors=3,
                            minSize=(min_dim, min_dim),
                        )
                        if len(f_det) > 0:
                            detections = [
                                (sw - int(x) - int(bw), int(y), int(bw), int(bh))
                                for (x, y, bw, bh) in f_det
                            ]
                except cv2.error:
                    detections = ()

        inv = 1.0 / scale
        regions: list[FaceRegion] = []
        for x, y, bw, bh in detections:
            rx = max(0, min(w - 1, int(round(x * inv))))
            ry = max(0, min(h - 1, int(round(y * inv))))
            rw = max(1, min(w - rx, int(round(bw * inv))))
            rh = max(1, min(h - ry, int(round(bh * inv))))
            regions.append(FaceRegion(rx, ry, rw, rh))
        return regions

    def prepare_face_array(self, frame_bgr: Any, region: FaceRegion) -> Any:
        """Crop, resize, and normalize a face ROI for CNN inference."""
        import numpy as np

        cv2 = self._cv2
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        roi = gray[region.y : region.y + region.height, region.x : region.x + region.width]
        if roi.size == 0:
            roi = gray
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
