"""Downstream AI application engine: mood-based music & mental-health wellness alerts."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from emotix.config import ActionConfig, DISTRESS_EMOTIONS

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
        "vibe": "Warm, Comforting & Uplifting",
        "genre": "Acoustic / Lo-Fi Chill",
        "tracks": [
            {"title": "Here Comes the Sun", "artist": "The Beatles", "bpm": 129},
            {"title": "Weightless", "artist": "Marconi Union", "bpm": 60},
            {"title": "Fix You", "artist": "Coldplay", "bpm": 138},
        ],
    },
    "Angry": {
        "vibe": "Grounding & De-escalation",
        "genre": "Ambient / Classical / Deep Focus",
        "tracks": [
            {"title": "Clair de Lune", "artist": "Claude Debussy", "bpm": 66},
            {"title": "Breathe Me", "artist": "Sia", "bpm": 120},
            {"title": "River Flows in You", "artist": "Yiruma", "bpm": 72},
        ],
    },
    "Fear": {
        "vibe": "Calming & Reassuring",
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
        "vibe": "Reset & Refresh",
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

WELLNESS_SUPPORT_RESOURCES: dict[str, Any] = {
    "title": "Supportive Wellness Check-In",
    "message": (
        "Emotix noticed sustained signs of emotional distress across recent frames. "
        "You are not alone—consider taking a short breathing break or reaching out to someone you trust."
    ),
    "breathing_prompt": "Box Breathing: Inhale 4s -> Hold 4s -> Exhale 4s -> Hold 4s.",
    "helplines": [
        {"region": "US & Canada", "contact": "Call or text 988 (Suicide & Crisis Lifeline)"},
        {"region": "India", "contact": "Kiran Helpline: 1800-599-0019 | Tele-MANAS: 14416"},
        {"region": "UK", "contact": "Samaritans: 116 123"},
        {"region": "International", "contact": "https://findahelpline.com/"},
    ],
}


@dataclass
class MoodSessionTracker:
    """Tracks recent emotion predictions to drive music and wellness actions."""

    config: ActionConfig = field(default_factory=ActionConfig)
    _history: deque[str] = field(init=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=self.config.distress_window_size)

    def record(self, emotion: str, confidence: float) -> dict[str, Any]:
        """Record a prediction and return recommended music + wellness status."""
        if confidence >= self.config.min_confidence_for_action:
            self._history.append(emotion)

        distress_count = sum(1 for item in self._history if item in DISTRESS_EMOTIONS)
        window_len = len(self._history)
        distress_ratio = (distress_count / window_len) if window_len > 0 else 0.0
        alert_triggered = (
            window_len >= max(3, self.config.distress_window_size // 2)
            and distress_ratio >= self.config.distress_ratio_threshold
        )

        playlist = MOOD_PLAYLISTS.get(emotion, MOOD_PLAYLISTS["Neutral"])
        return {
            "recommended_music": playlist,
            "wellness_monitor": {
                "window_samples": window_len,
                "window_capacity": self.config.distress_window_size,
                "distress_count": distress_count,
                "distress_ratio": round(distress_ratio, 3),
                "threshold": self.config.distress_ratio_threshold,
                "recent_emotions": list(self._history),
                "alert_triggered": alert_triggered,
                "support": WELLNESS_SUPPORT_RESOURCES if alert_triggered else None,
            },
        }

    def reset(self) -> None:
        """Clear recorded session history."""
        self._history.clear()
