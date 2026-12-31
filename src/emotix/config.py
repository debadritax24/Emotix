"""Central configuration for the Emotix emotion recognition pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

EMOTION_LABELS: tuple[str, ...] = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
)

EMOTION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Angry": (59, 59, 239),
    "Disgust": (84, 175, 102),
    "Fear": (212, 114, 171),
    "Happy": (76, 206, 130),
    "Sad": (235, 139, 79),
    "Surprise": (46, 195, 245),
    "Neutral": (175, 169, 158),
}

EMOTION_EMOJIS: dict[str, str] = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Sad": "😢",
    "Surprise": "😲",
    "Neutral": "😐",
}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters and input specifications for the Emotix CNN."""

    image_size: tuple[int, int] = (48, 48)
    channels: int = 1
    num_classes: int = len(EMOTION_LABELS)
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3
    dropout_rate: float = 0.25
    dense_dropout_rate: float = 0.5
    default_model_path: Path = Path(
        os.getenv("EMOTIX_MODEL_PATH", "").strip() or str(MODELS_DIR / "emotix_cnn.keras")
    )


@dataclass(frozen=True)
class ActionConfig:
    """Configuration for optional user-initiated expression features."""

    history_window_size: int = _env_int("EMOTIX_HISTORY_WINDOW", 10, minimum=1)
    min_confidence_for_action: float = 0.20
