"""Database persistence layer supporting MongoDB and SQLite with per-user ownership."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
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
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _session_conn(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection that commits/rolls back and always closes."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """No persistent pool held by SQLite backend; connections close per operation."""
        return None

    def _init_schema(self) -> None:
        with self._session_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploaded_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_id TEXT NOT NULL DEFAULT '',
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
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(uploaded_analyses)").fetchall()
            }
            if "owner_id" not in cols:
                conn.execute(
                    "ALTER TABLE uploaded_analyses ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_uploaded_owner ON uploaded_analyses(owner_id, id DESC)"
            )

    def ping(self) -> bool:
        try:
            with self._session_conn() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def save_upload(
        self,
        *,
        owner_id: str,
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
        """Store an uploaded image and its predicted facial expression for owner_id."""
        if not owner_id:
            raise ValueError("owner_id is required to save an upload.")
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._session_conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO uploaded_analyses (
                    owner_id, created_at, filename, mime_type, image_blob,
                    expression, confidence, mode, face_detected,
                    processing_ms, probabilities_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_id,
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
            return str(cur.lastrowid)

    def list_uploads(self, *, owner_id: str, limit: int = 24) -> list[dict[str, Any]]:
        """Return recent stored uploads owned by owner_id (metadata only)."""
        if not owner_id:
            return []
        with self._session_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, filename, mime_type,
                       length(image_blob) AS size_bytes,
                       expression, confidence, mode, face_detected,
                       processing_ms, probabilities_json
                FROM uploaded_analyses
                WHERE owner_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (owner_id, limit),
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

    def get_upload_image(self, record_id: str, *, owner_id: str) -> tuple[bytes, str] | None:
        """Retrieve raw image bytes and MIME type only if owned by owner_id."""
        if not owner_id:
            return None
        try:
            pk = int(record_id)
        except ValueError:
            return None
        with self._session_conn() as conn:
            row = conn.execute(
                "SELECT image_blob, mime_type FROM uploaded_analyses WHERE id = ? AND owner_id = ?",
                (pk, owner_id),
            ).fetchone()
        if row is None:
            return None
        return bytes(row["image_blob"]), str(row["mime_type"])

    def delete_upload(self, record_id: str, *, owner_id: str) -> bool:
        """Delete a stored upload only if owned by owner_id."""
        if not owner_id:
            return False
        try:
            pk = int(record_id)
        except ValueError:
            return False
        with self._session_conn() as conn:
            cur = conn.execute(
                "DELETE FROM uploaded_analyses WHERE id = ? AND owner_id = ?",
                (pk, owner_id),
            )
            return cur.rowcount > 0

    def clear_uploads(self, *, owner_id: str) -> int:
        """Delete all stored uploads owned by owner_id."""
        if not owner_id:
            return 0
        with self._session_conn() as conn:
            cur = conn.execute(
                "DELETE FROM uploaded_analyses WHERE owner_id = ?",
                (owner_id,),
            )
            return int(cur.rowcount)

    def count_uploads(self, *, owner_id: str) -> int:
        """Return total number of stored uploads owned by owner_id."""
        if not owner_id:
            return 0
        with self._session_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM uploaded_analyses WHERE owner_id = ?",
                (owner_id,),
            ).fetchone()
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
            self._client = None
            return

        from pymongo import DESCENDING, MongoClient

        uri = (mongo_uri or os.getenv("EMOTIX_MONGO_URI", "")).strip()
        if not uri:
            raise RuntimeError("EMOTIX_MONGO_URI must be set when using MongoDB backend.")
        database_name = (db_name or os.getenv("EMOTIX_MONGO_DB", "emotix")).strip() or "emotix"
        self._client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        self._client.admin.command("ping")
        self._collection = self._client[database_name]["uploaded_analyses"]
        self._collection.create_index([("owner_id", 1), ("_id", DESCENDING)])

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def ping(self) -> bool:
        try:
            if self._client is not None:
                self._client.admin.command("ping")
                return True
            self._collection.count_documents({})
            return True
        except Exception:
            return False

    def save_upload(
        self,
        *,
        owner_id: str,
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

        if not owner_id:
            raise ValueError("owner_id is required to save an upload.")
        doc = {
            "owner_id": owner_id,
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

    def list_uploads(self, *, owner_id: str, limit: int = 24) -> list[dict[str, Any]]:
        if not owner_id:
            return []
        cursor = (
            self._collection.find({"owner_id": owner_id}, {"image_blob": 0})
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

    def get_upload_image(self, record_id: str, *, owner_id: str) -> tuple[bytes, str] | None:
        from bson import ObjectId

        if not owner_id:
            return None
        try:
            oid = ObjectId(record_id)
        except Exception:
            return None
        doc = self._collection.find_one(
            {"_id": oid, "owner_id": owner_id},
            {"image_blob": 1, "mime_type": 1},
        )
        if doc is None:
            return None
        return bytes(doc["image_blob"]), str(doc["mime_type"])

    def delete_upload(self, record_id: str, *, owner_id: str) -> bool:
        from bson import ObjectId

        if not owner_id:
            return False
        try:
            oid = ObjectId(record_id)
        except Exception:
            return False
        res = self._collection.delete_one({"_id": oid, "owner_id": owner_id})
        return res.deleted_count > 0

    def clear_uploads(self, *, owner_id: str) -> int:
        if not owner_id:
            return 0
        res = self._collection.delete_many({"owner_id": owner_id})
        return int(res.deleted_count)

    def count_uploads(self, *, owner_id: str) -> int:
        if not owner_id:
            return 0
        return int(self._collection.count_documents({"owner_id": owner_id}))


def create_database() -> EmotixDatabase | MongoEmotixDatabase | None:
    """Select MongoDB or SQLite strictly without silent fallback on failure."""
    is_prod = os.getenv("EMOTIX_ENV", "").strip().lower() == "production"
    default_backend = "mongodb" if is_prod else "auto"
    backend = os.getenv("EMOTIX_DB_BACKEND", default_backend).strip().lower()
    mongo_uri = os.getenv("EMOTIX_MONGO_URI", "").strip()

    if backend == "disabled":
        return None

    if backend == "sqlite":
        if is_prod:
            raise RuntimeError("SQLite backend is not allowed in production mode.")
        return EmotixDatabase()

    if backend == "mongodb":
        return MongoEmotixDatabase(mongo_uri=mongo_uri)

    if backend == "auto":
        if mongo_uri:
            return MongoEmotixDatabase(mongo_uri=mongo_uri)
        if is_prod:
            raise RuntimeError("EMOTIX_MONGO_URI must be set in production when database is enabled.")
        return EmotixDatabase()

    raise ValueError(f"Unsupported EMOTIX_DB_BACKEND value: {backend!r}")
