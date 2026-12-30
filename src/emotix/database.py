"""Database persistence layer supporting MongoDB and SQLite for uploaded images."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from emotix.config import DATA_DIR


class EmotixDatabase:
    """SQLite storage backend for uploaded facial images and expression results."""

    backend_name: str = "sqlite"

    def __init__(self, db_path: Path | str | None = None) -> None:
        default_path = Path(os.getenv("EMOTIX_DB_PATH", str(DATA_DIR / "emotix.db")))
        self.db_path = Path(db_path) if db_path else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploaded_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    image_blob BLOB NOT NULL,
                    expression TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    mode TEXT NOT NULL,
                    face_detected INTEGER NOT NULL,
                    processing_ms REAL NOT NULL,
                    probabilities_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_upload(
        self,
        *,
        filename: str,
        mime_type: str,
        image_bytes: bytes,
        expression: str,
        confidence: float,
        mode: str,
        face_detected: bool,
        processing_ms: float,
        probabilities: dict[str, float],
    ) -> str:
        """Store an uploaded image and its predicted facial expression."""
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO uploaded_analyses (
                    created_at, filename, mime_type, image_blob,
                    expression, confidence, mode, face_detected,
                    processing_ms, probabilities_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    filename or "upload.jpg",
                    mime_type or "image/jpeg",
                    sqlite3.Binary(image_bytes),
                    expression,
                    float(confidence),
                    mode,
                    1 if face_detected else 0,
                    float(processing_ms),
                    json.dumps(probabilities),
                ),
            )
            conn.commit()
            return str(cur.lastrowid)

    def list_uploads(self, limit: int = 24) -> list[dict[str, Any]]:
        """Return recent stored uploads (metadata only, newest first)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, filename, mime_type,
                       length(image_blob) AS size_bytes,
                       expression, confidence, mode, face_detected,
                       processing_ms, probabilities_json
                FROM uploaded_analyses
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            rec_id = str(r["id"])
            items.append(
                {
                    "id": rec_id,
                    "created_at": r["created_at"],
                    "filename": r["filename"],
                    "mime_type": r["mime_type"],
                    "size_bytes": r["size_bytes"],
                    "expression": r["expression"],
                    "confidence": r["confidence"],
                    "mode": r["mode"],
                    "face_detected": bool(r["face_detected"]),
                    "processing_ms": r["processing_ms"],
                    "probabilities": json.loads(r["probabilities_json"]),
                    "image_url": f"/api/uploads/{rec_id}/image",
                }
            )
        return items

    def get_upload_image(self, record_id: str) -> tuple[bytes, str] | None:
        """Retrieve raw image bytes and MIME type for a stored upload."""
        try:
            pk = int(record_id)
        except ValueError:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT image_blob, mime_type FROM uploaded_analyses WHERE id = ?",
                (pk,),
            ).fetchone()
        if row is None:
            return None
        return bytes(row["image_blob"]), str(row["mime_type"])

    def delete_upload(self, record_id: str) -> bool:
        """Delete a single stored upload by ID."""
        try:
            pk = int(record_id)
        except ValueError:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM uploaded_analyses WHERE id = ?",
                (pk,),
            )
            conn.commit()
            return cur.rowcount > 0

    def clear_uploads(self) -> int:
        """Delete all stored uploads and return the number of removed rows."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM uploaded_analyses")
            conn.commit()
            return int(cur.rowcount)

    def count_uploads(self) -> int:
        """Return total number of stored uploads."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM uploaded_analyses").fetchone()
        return int(row["cnt"]) if row else 0


class MongoEmotixDatabase:
    """MongoDB storage backend for uploaded facial images and expression results."""

    backend_name: str = "mongodb"

    def __init__(
        self,
        mongo_uri: str | None = None,
        db_name: str | None = None,
        collection: Any = None,
    ) -> None:
        if collection is not None:
            self._collection = collection
            return

        from pymongo import MongoClient

        uri = mongo_uri or os.getenv("EMOTIX_MONGO_URI", "mongodb://localhost:27017")
        database_name = db_name or os.getenv("EMOTIX_MONGO_DB", "emotix")
        self._client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        self._client.admin.command("ping")
        self._collection = self._client[database_name]["uploaded_analyses"]

    def save_upload(
        self,
        *,
        filename: str,
        mime_type: str,
        image_bytes: bytes,
        expression: str,
        confidence: float,
        mode: str,
        face_detected: bool,
        processing_ms: float,
        probabilities: dict[str, float],
    ) -> str:
        from bson.binary import Binary

        doc = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "filename": filename or "upload.jpg",
            "mime_type": mime_type or "image/jpeg",
            "image_blob": Binary(image_bytes),
            "size_bytes": len(image_bytes),
            "expression": expression,
            "confidence": float(confidence),
            "mode": mode,
            "face_detected": bool(face_detected),
            "processing_ms": float(processing_ms),
            "probabilities": probabilities,
        }
        result = self._collection.insert_one(doc)
        return str(result.inserted_id)

    def list_uploads(self, limit: int = 24) -> list[dict[str, Any]]:
        cursor = (
            self._collection.find({}, {"image_blob": 0})
            .sort("_id", -1)
            .limit(limit)
        )
        items: list[dict[str, Any]] = []
        for doc in cursor:
            rec_id = str(doc["_id"])
            items.append(
                {
                    "id": rec_id,
                    "created_at": doc["created_at"],
                    "filename": doc["filename"],
                    "mime_type": doc["mime_type"],
                    "size_bytes": doc.get("size_bytes", 0),
                    "expression": doc["expression"],
                    "confidence": doc["confidence"],
                    "mode": doc["mode"],
                    "face_detected": bool(doc["face_detected"]),
                    "processing_ms": doc["processing_ms"],
                    "probabilities": doc["probabilities"],
                    "image_url": f"/api/uploads/{rec_id}/image",
                }
            )
        return items

    def get_upload_image(self, record_id: str) -> tuple[bytes, str] | None:
        from bson import ObjectId

        try:
            oid = ObjectId(record_id)
        except Exception:
            return None
        doc = self._collection.find_one({"_id": oid}, {"image_blob": 1, "mime_type": 1})
        if doc is None:
            return None
        return bytes(doc["image_blob"]), str(doc["mime_type"])

    def delete_upload(self, record_id: str) -> bool:
        from bson import ObjectId

        try:
            oid = ObjectId(record_id)
        except Exception:
            return False
        res = self._collection.delete_one({"_id": oid})
        return res.deleted_count > 0

    def clear_uploads(self) -> int:
        res = self._collection.delete_many({})
        return int(res.deleted_count)

    def count_uploads(self) -> int:
        return int(self._collection.count_documents({}))


def create_database() -> EmotixDatabase | MongoEmotixDatabase:
    """Select MongoDB when configured/reachable, or fall back to SQLite."""
    backend = os.getenv("EMOTIX_DB_BACKEND", "auto").strip().lower()
    mongo_uri = os.getenv("EMOTIX_MONGO_URI")

    if backend == "sqlite":
        return EmotixDatabase()

    if backend == "mongodb":
        return MongoEmotixDatabase(mongo_uri=mongo_uri)

    # Auto mode: use MongoDB if EMOTIX_MONGO_URI is set or local mongod responds
    if mongo_uri or backend == "auto":
        try:
            return MongoEmotixDatabase(mongo_uri=mongo_uri)
        except Exception:
            return EmotixDatabase()
    return EmotixDatabase()
