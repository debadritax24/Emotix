"""Optional user-initiated expression features (safe visible-expression playlists)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import threading
from typing import Any

from emotix.config import ActionConfig

MOOD_PLAYLISTS: dict[str, dict[str, Any]] = {
    "Happy": {
        "vibe": "Upbeat & Energetic",
        "genre": "Pop / Indie Dance",
        "tracks": [
            {"title": "Walking on Sunshine", "artist": "Katrina & The Waves", "bpm": 110},
            {"title": "Good as Hell", "artist": "Lizzo", "bpm": 96},
            {"title": "Levitating", "artist": "Dua Lipa", "bpm": 103},
        ],
    },
    "Sad": {
        "vibe": "Warm Acoustic & Lo-Fi",
        "genre": "Acoustic / Lo-Fi Chill",
        "tracks": [
            {"title": "Here Comes the Sun", "artist": "The Beatles", "bpm": 129},
            {"title": "Weightless", "artist": "Marconi Union", "bpm": 60},
            {"title": "Fix You", "artist": "Coldplay", "bpm": 138},
        ],
    },
    "Angry": {
        "vibe": "Classical & Deep Focus",
        "genre": "Ambient / Classical / Deep Focus",
        "tracks": [
            {"title": "Clair de Lune", "artist": "Claude Debussy", "bpm": 66},
            {"title": "Breathe Me", "artist": "Sia", "bpm": 120},
            {"title": "River Flows in You", "artist": "Yiruma", "bpm": 72},
        ],
    },
    "Fear": {
        "vibe": "Soft Piano & Nature Ambient",
        "genre": "Soft Piano / Nature Ambient",
        "tracks": [
            {"title": "Gymnopédie No. 1", "artist": "Erik Satie", "bpm": 72},
            {"title": "Weightless (Ambient)", "artist": "Marconi Union", "bpm": 60},
            {"title": "Holocene", "artist": "Bon Iver", "bpm": 88},
        ],
    },
    "Surprise": {
        "vibe": "Curious & Dynamic",
        "genre": "Synthwave / Electronic",
        "tracks": [
            {"title": "Midnight City", "artist": "M83", "bpm": 105},
            {"title": "Electric Feel", "artist": "MGMT", "bpm": 103},
            {"title": "Dreams", "artist": "Fleetwood Mac", "bpm": 120},
        ],
    },
    "Disgust": {
        "vibe": "Instrumental & Jazz",
        "genre": "Instrumental / Jazz",
        "tracks": [
            {"title": "Take Five", "artist": "Dave Brubeck", "bpm": 174},
            {"title": "So What", "artist": "Miles Davis", "bpm": 136},
            {"title": "Blue in Green", "artist": "Miles Davis", "bpm": 54},
        ],
    },
    "Neutral": {
        "vibe": "Steady Focus & Flow",
        "genre": "Lo-Fi Beats / Study",
        "tracks": [
            {"title": "Luv(sic) pt3", "artist": "Nujabes", "bpm": 92},
            {"title": "Aruarian Dance", "artist": "Nujabes", "bpm": 89},
            {"title": "Bloom", "artist": "ODESZA", "bpm": 100},
        ],
    },
}


@dataclass
class MoodSessionTracker:
    """Tracks recent visible expression predictions for optional music suggestions.

    Strictly avoids inferring psychological states or triggering crisis alerts.
    """

    config: ActionConfig = field(default_factory=ActionConfig)
    _history: deque[str] = field(init=False)
    _lock: threading.RLock = field(init=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=self.config.history_window_size)
        self._lock = threading.RLock()

    def record(self, emotion: str, confidence: float) -> dict[str, Any]:
        """Record a visible expression prediction and return music suggestions."""
        with self._lock:
            if confidence >= self.config.min_confidence_for_action:
                self._history.append(emotion)

            playlist = MOOD_PLAYLISTS.get(emotion, MOOD_PLAYLISTS["Neutral"])
            history_snapshot = list(self._history)

        return {
            "recommended_music": playlist,
            "expression_window": {
                "window_samples": len(history_snapshot),
                "window_capacity": self.config.history_window_size,
                "recent_expressions": history_snapshot,
                "expression_counts": dict(Counter(history_snapshot)),
            },
        }

    def reset(self) -> None:
        """Clear recorded session expression history."""
        with self._lock:
            self._history.clear()
