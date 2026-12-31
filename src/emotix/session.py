"""Thread-safe per-session analytics and bounded LRU state storage."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from datetime import datetime, timezone
from typing import Any

from emotix.actions import MoodSessionTracker
from emotix.config import EMOTION_LABELS

MAX_SESSIONS = 512


class SessionAnalytics:
    """Thread-safe in-memory per-browser-session analytics from observed predictions."""

    def __init__(self, max_entries: int = 50) -> None:
        self._lock = threading.RLock()
        self.counts: dict[str, int] = {label: 0 for label in EMOTION_LABELS}
        self.total_predictions: int = 0
        self.total_confidence: float = 0.0
        self.total_latency_ms: float = 0.0
        self.history: deque[dict[str, Any]] = deque(maxlen=max_entries)

    def record(
        self,
        emotion: str,
        confidence: float,
        mode: str,
        source: str,
        face_detected: bool,
        processing_ms: float,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "expression": emotion,
            "confidence": round(confidence, 4),
            "mode": mode,
            "source": source,
            "face_detected": face_detected,
            "processing_ms": processing_ms,
        }
        with self._lock:
            if emotion in self.counts:
                self.counts[emotion] += 1
            self.total_predictions += 1
            self.total_confidence += confidence
            self.total_latency_ms += processing_ms
            self.history.appendleft(entry)
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_conf = (
                round(self.total_confidence / self.total_predictions, 4)
                if self.total_predictions > 0
                else 0.0
            )
            avg_ms = (
                round(self.total_latency_ms / self.total_predictions, 1)
                if self.total_predictions > 0
                else 0.0
            )
            dominant = (
                max(self.counts, key=lambda k: self.counts[k])
                if self.total_predictions > 0
                else None
            )
            return {
                "total_predictions": self.total_predictions,
                "dominant_expression": dominant,
                "avg_confidence": avg_conf,
                "avg_processing_ms": avg_ms,
                "counts": dict(self.counts),
                "recent_sessions": list(self.history),
            }

    def reset(self) -> None:
        with self._lock:
            self.counts = {label: 0 for label in EMOTION_LABELS}
            self.total_predictions = 0
            self.total_confidence = 0.0
            self.total_latency_ms = 0.0
            self.history.clear()


class SessionStateStore:
    """Thread-safe bounded LRU store isolating analytics and trackers per session."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[SessionAnalytics, MoodSessionTracker]] = (
            OrderedDict()
        )

    def peek(self, sid: str | None) -> tuple[SessionAnalytics, MoodSessionTracker] | None:
        """Return existing session state without creating or evicting entries."""
        if not sid:
            return None
        with self._lock:
            return self._sessions.get(sid)

    def get(self, sid: str) -> tuple[SessionAnalytics, MoodSessionTracker]:
        with self._lock:
            if sid in self._sessions:
                self._sessions.move_to_end(sid)
                return self._sessions[sid]
            pair = (SessionAnalytics(), MoodSessionTracker())
            self._sessions[sid] = pair
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return pair
