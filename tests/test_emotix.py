"""Unit, security, and production readiness tests for EMOTIX."""

from __future__ import annotations

import base64
import functools
import hashlib
import http.server
import io
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from emotix.actions import MOOD_PLAYLISTS, MoodSessionTracker
from emotix.config import EMOTION_LABELS, ActionConfig, ModelConfig
from emotix.predictor import EmotionPredictor


def _make_sample_png_bytes(width: int = 96, height: int = 96) -> bytes:
    img = Image.new("RGB", (width, height), color=(180, 190, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_dummy_keras_model(path: Path) -> Path:
    """Create a minimal valid .keras classifier for CI/production tests without repo weights."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(48, 48, 1)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(len(EMOTION_LABELS), activation="softmax"),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


@contextmanager
def _temp_env(**overrides: str | None):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


class _MiniRedisState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.counts: dict[str, int] = {}
        self.expiries: dict[str, float] = {}

    def incr_expire(self, key: str, ttl: int, amount: int = 1) -> int:
        now = time.monotonic()
        with self.lock:
            if key in self.expiries and self.expiries[key] <= now:
                self.counts.pop(key, None)
                self.expiries.pop(key, None)
            val = self.counts.get(key, 0) + amount
            self.counts[key] = val
            if key not in self.expiries:
                self.expiries[key] = now + ttl
            return val

    def get_int(self, key: str) -> int | None:
        now = time.monotonic()
        with self.lock:
            if key in self.expiries and self.expiries[key] <= now:
                self.counts.pop(key, None)
                self.expiries.pop(key, None)
            return self.counts.get(key)


class _MiniRespHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        state: _MiniRedisState = self.server.redis_state  # type: ignore[attr-defined]
        while True:
            cmd = self._read_resp()
            if not cmd:
                break
            op = cmd[0].upper()
            if op == "PING":
                self.wfile.write(b"+PONG\r\n")
            elif op == "QUIT":
                self.wfile.write(b"+OK\r\n")
                break
            elif op in {"CLIENT", "SELECT", "AUTH"}:
                self.wfile.write(b"+OK\r\n")
            elif op == "HELLO":
                self.wfile.write(b"-ERR unknown command 'HELLO'\r\n")
            elif op == "SCRIPT" and len(cmd) >= 3 and cmd[1].upper() == "LOAD":
                sha = hashlib.sha1(cmd[2].encode("utf-8")).hexdigest().encode("ascii")
                self.wfile.write(b"$" + str(len(sha)).encode() + b"\r\n" + sha + b"\r\n")
            elif op in {"EVALSHA", "EVAL"}:
                # EVALSHA sha numkeys key expiry amount
                key = cmd[3]
                expiry = int(cmd[4])
                amount = int(cmd[5]) if len(cmd) > 5 else 1
                val = state.incr_expire(key, expiry, amount)
                self.wfile.write(f":{val}\r\n".encode("ascii"))
            elif op == "INCR":
                val = state.incr_expire(cmd[1], 60, 1)
                self.wfile.write(f":{val}\r\n".encode("ascii"))
            elif op == "EXPIRE":
                self.wfile.write(b":1\r\n")
            elif op in {"TTL", "PTTL"}:
                self.wfile.write(b":60\r\n")
            elif op == "GET":
                v = state.get_int(cmd[1])
                if v is None:
                    self.wfile.write(b"$-1\r\n")
                else:
                    s = str(v).encode("ascii")
                    self.wfile.write(b"$" + str(len(s)).encode() + b"\r\n" + s + b"\r\n")
            elif op == "DEL":
                with state.lock:
                    removed = 1 if state.counts.pop(cmd[1], None) is not None else 0
                    state.expiries.pop(cmd[1], None)
                self.wfile.write(f":{removed}\r\n".encode("ascii"))
            else:
                self.wfile.write(b"+OK\r\n")
            self.wfile.flush()

    def _read_resp(self) -> list[str] | None:
        line = self.rfile.readline()
        if not line:
            return None
        if line.startswith(b"*"):
            count = int(line[1:].strip())
            parts: list[str] = []
            for _ in range(count):
                hdr = self.rfile.readline()
                size = int(hdr[1:].strip())
                data = self.rfile.read(size)
                self.rfile.read(2)  # CRLF
                parts.append(data.decode("utf-8", errors="replace"))
            return parts
        return line.decode("utf-8", errors="replace").strip().split()


@contextmanager
def _mini_redis_server():
    class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _Server(("127.0.0.1", 0), _MiniRespHandler)
    srv.redis_state = _MiniRedisState()  # type: ignore[attr-defined]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        srv.shutdown()
        srv.server_close()


class TestEmotixCore(unittest.TestCase):
    def test_emotion_labels_count(self) -> None:
        cfg = ModelConfig()
        self.assertEqual(len(EMOTION_LABELS), 7)
        self.assertEqual(cfg.num_classes, 7)

    def test_demo_predictor_returns_valid_probabilities(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        self.assertFalse(predictor.is_cnn_loaded)

        pred = predictor.predict_image_bytes(_make_sample_png_bytes())
        self.assertIn(pred.emotion, EMOTION_LABELS)
        self.assertEqual(pred.mode, "demo-heuristic")
        self.assertAlmostEqual(sum(pred.probabilities.values()), 1.0, places=4)
        self.assertGreater(pred.confidence, 0.0)

    def test_small_48x48_image_does_not_crash_opencv(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        pred = predictor.predict_image_bytes(_make_sample_png_bytes(48, 48))
        self.assertIn(pred.emotion, EMOTION_LABELS)

    def test_missing_model_without_fallback_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=False)

    def test_production_forbids_fallback_and_legacy_h5(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "CNN_model.h5").write_bytes(b"\x89HDF\r\n\x1a\nfake")
            target = tmp / "emotix_cnn.keras"

            with _temp_env(EMOTIX_ENV="production", EMOTIX_MODEL_SHA256=None):
                # Must not fall back to CNN_model.h5 or heuristic in production
                with self.assertRaises(FileNotFoundError):
                    EmotionPredictor(model_path=target)
                with self.assertRaises(ValueError):
                    EmotionPredictor(model_path=target, demo_fallback=True)

            # Wrong SHA-256 on an existing production artifact must also fail loudly
            with zipfile.ZipFile(target, "w") as zf:
                zf.writestr("config.json", "{}")
            with _temp_env(EMOTIX_ENV="production", EMOTIX_MODEL_SHA256="0" * 64):
                with self.assertRaises(RuntimeError):
                    EmotionPredictor(model_path=target)

    def test_mood_playlists_cover_all_emotions(self) -> None:
        for label in EMOTION_LABELS:
            self.assertIn(label, MOOD_PLAYLISTS)
            self.assertTrue(len(MOOD_PLAYLISTS[label]["tracks"]) >= 1)

    def test_expression_tracker_is_safe_and_resettable(self) -> None:
        tracker = MoodSessionTracker(ActionConfig(history_window_size=6))
        res = tracker.record("Sad", 0.85)
        self.assertIn("recommended_music", res)
        self.assertIn("expression_window", res)
        self.assertNotIn("wellness_monitor", res)
        self.assertEqual(res["expression_window"]["window_samples"], 1)

        tracker.record("Sad", 0.90)
        res3 = tracker.record("Angry", 0.90)
        self.assertEqual(res3["expression_window"]["window_samples"], 3)
        self.assertEqual(res3["expression_window"]["expression_counts"]["Sad"], 2)

        tracker.reset()
        res_after_reset = tracker.record("Happy", 0.95)
        self.assertEqual(res_after_reset["expression_window"]["window_samples"], 1)

    def test_require_face_returns_none_when_no_face_found(self) -> None:
        predictor = EmotionPredictor(model_path=Path("nonexistent.keras"), demo_fallback=True)
        if not predictor.preprocessor.has_opencv:
            self.skipTest("OpenCV not installed")
        res = predictor.predict_image_bytes(_make_sample_png_bytes(160, 160), require_face=True)
        self.assertIsNone(res)

    def test_production_requires_secret_key_and_redis(self) -> None:
        import app as app_module

        with _temp_env(
            EMOTIX_ENV="production",
            SECRET_KEY=None,
            EMOTIX_REDIS_URL="redis://127.0.0.1:6379/0",
            EMOTIX_DB_BACKEND="disabled",
            EMOTIX_DEMO_FALLBACK="false",
        ):
            with self.assertRaises(RuntimeError):
                app_module.create_app()

        with _temp_env(
            EMOTIX_ENV="production",
            SECRET_KEY="super-secret-prod-key-for-testing",
            EMOTIX_REDIS_URL=None,
            REDIS_URL=None,
            EMOTIX_DB_BACKEND="disabled",
            EMOTIX_DEMO_FALLBACK="false",
        ):
            with self.assertRaises(RuntimeError):
                app_module.create_app()

        # Unreachable Redis URL must fail rather than silently switching to memory://
        with _temp_env(
            EMOTIX_ENV="production",
            SECRET_KEY="super-secret-prod-key-for-testing",
            EMOTIX_REDIS_URL="redis://127.0.0.1:1/0",
            EMOTIX_DB_BACKEND="disabled",
            EMOTIX_DEMO_FALLBACK="false",
        ):
            with self.assertRaises(RuntimeError):
                app_module.create_app()

    def test_health_read_only_and_dependency_failures(self) -> None:
        import app as app_module

        with _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="false",
            EMOTIX_DB_BACKEND="auto",
            EMOTIX_REDIS_URL=None,
        ):
            test_app = app_module.create_app()
            ext = test_app.extensions["emotix"]
            client = test_app.test_client()

            # Health check must NOT mutate SessionStateStore or leak analytics/upload counts
            before_sessions = len(ext["session_store"]._sessions)
            resp = client.get("/api/health")
            after_sessions = len(ext["session_store"]._sessions)
            self.assertEqual(before_sessions, after_sessions)
            self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
            payload = resp.get_json()
            self.assertNotIn("stored_uploads_count", payload)
            self.assertNotIn("session_stats", payload)

            # Force DB ping failure -> 503
            class _BrokenDB:
                backend_name = "mongodb"

                def ping(self) -> bool:
                    return False

            ext["db"] = _BrokenDB()
            bad_db = client.get("/api/health")
            self.assertEqual(bad_db.status_code, 503)
            self.assertFalse(bad_db.get_json()["checks"]["database"]["ok"])

            # Force Redis ping failure -> 503
            ext["db"] = None

            class _BrokenRedis:
                def ping(self) -> bool:
                    raise ConnectionError("redis down")

            ext["redis_client"] = _BrokenRedis()
            bad_redis = client.get("/api/health")
            self.assertEqual(bad_redis.status_code, 503)
            self.assertFalse(bad_redis.get_json()["checks"]["redis"]["ok"])

    def test_session_isolation_cors_and_secure_cookies(self) -> None:
        import app as app_module

        with _mini_redis_server() as redis_url, _temp_env(
            EMOTIX_ENV="production",
            SECRET_KEY="test-prod-secret-key-32bytes-min",
            EMOTIX_REDIS_URL=redis_url,
            EMOTIX_CORS_ORIGINS="https://app.emotix.example",
            EMOTIX_SESSION_COOKIE_SECURE="true",
            EMOTIX_ENABLE_UPLOAD_DB="false",
            EMOTIX_DB_BACKEND="sqlite",  # verify SQLite forbidden in prod below
        ):
            with self.assertRaises(RuntimeError):
                app_module.create_app()

        with tempfile.TemporaryDirectory() as tmpdir, _mini_redis_server() as redis_url:
            dummy_model = _make_dummy_keras_model(Path(tmpdir) / "test_prod.keras")
            with _temp_env(
                EMOTIX_ENV="production",
                SECRET_KEY="test-prod-secret-key-32bytes-min",
                EMOTIX_REDIS_URL=redis_url,
                EMOTIX_CORS_ORIGINS="https://app.emotix.example",
                EMOTIX_SESSION_COOKIE_SECURE="true",
                EMOTIX_ENABLE_UPLOAD_DB="false",
                EMOTIX_DB_BACKEND="disabled",
                EMOTIX_MODEL_PATH=str(dummy_model),
                EMOTIX_MODEL_SHA256=None,
            ):
                prod_app = app_module.create_app()
                prod_app.extensions["emotix"]["limiter"].enabled = False
                client_a = prod_app.test_client()
                client_b = prod_app.test_client()

                # CORS allowed vs disallowed origin
                allowed = client_a.get(
                    "/api/health", headers={"Origin": "https://app.emotix.example"}
                )
                self.assertEqual(
                    allowed.headers.get("Access-Control-Allow-Origin"),
                    "https://app.emotix.example",
                )
                disallowed = client_a.get(
                    "/api/health", headers={"Origin": "https://evil.example"}
                )
                self.assertIsNone(disallowed.headers.get("Access-Control-Allow-Origin"))

                # Homepage does NOT eagerly issue a session cookie or allocate session state
                home = client_a.get("/")
                self.assertEqual(home.status_code, 200)
                html = home.get_data(as_text=True)
                self.assertNotIn("uploads-gallery", html)
                self.assertNotIn("Suicide & Crisis Lifeline", html)
                self.assertEqual(home.headers.getlist("Set-Cookie"), [])

                # Session analytics isolation between Client A and Client B
                up_a = client_a.post(
                    "/api/predict",
                    data={"image": (io.BytesIO(_make_sample_png_bytes(48, 48)), "a.png"), "source": "upload"},
                    content_type="multipart/form-data",
                )
                self.assertEqual(up_a.status_code, 200)
                self.assertEqual(up_a.get_json()["session_stats"]["total_predictions"], 1)
                cookies = up_a.headers.getlist("Set-Cookie")
                self.assertTrue(any("HttpOnly" in c and "SameSite=Lax" in c and "Secure" in c for c in cookies))

                up_b = client_b.post(
                    "/api/predict",
                    data={"image": (io.BytesIO(_make_sample_png_bytes(48, 48)), "b.png"), "source": "upload"},
                    content_type="multipart/form-data",
                )
                self.assertEqual(up_b.status_code, 200)
                self.assertEqual(up_b.get_json()["session_stats"]["total_predictions"], 1)

                reset_a = client_a.post("/api/reset")
                self.assertEqual(reset_a.status_code, 200)
            self.assertEqual(reset_a.get_json()["session_stats"]["total_predictions"], 0)

    def test_upload_disabled_and_authenticated_ownership_isolation(self) -> None:
        import app as app_module

        # 1. When EMOTIX_ENABLE_UPLOAD_DB=false, all /api/uploads* routes return 404
        with _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="false",
            EMOTIX_REDIS_URL=None,
        ):
            app_off = app_module.create_app()
            c_off = app_off.test_client()
            self.assertEqual(c_off.get("/api/uploads").status_code, 404)
            self.assertEqual(c_off.get("/api/uploads/1/image").status_code, 404)
            self.assertEqual(c_off.delete("/api/uploads/1").status_code, 404)
            self.assertEqual(c_off.post("/api/uploads/clear").status_code, 404)

        # 2. When EMOTIX_ENABLE_UPLOAD_DB=true, Bearer auth & per-user ownership are enforced
        with tempfile.TemporaryDirectory() as tmpdir, _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="true",
            EMOTIX_DB_BACKEND="sqlite",
            EMOTIX_DB_PATH=str(Path(tmpdir) / "auth_uploads.db"),
            EMOTIX_API_TOKENS="tok_alice:alice,tok_bob:bob",
            EMOTIX_REDIS_URL=None,
        ):
            app_on = app_module.create_app()
            app_on.extensions["emotix"]["limiter"].enabled = False
            alice = app_on.test_client()
            bob = app_on.test_client()
            anon = app_on.test_client()

            # Browser session cookie alone must NOT authorize /api/uploads*
            anon.get("/")
            self.assertEqual(anon.get("/api/uploads").status_code, 401)
            self.assertEqual(anon.post("/api/uploads/clear").status_code, 401)

            sample = _make_sample_png_bytes(48, 48)
            # Attempting to persist without Bearer token -> 401
            unauth_save = anon.post(
                "/api/predict",
                data={"image": (io.BytesIO(sample), "x.png"), "source": "upload", "save_to_db": "true"},
                content_type="multipart/form-data",
            )
            self.assertEqual(unauth_save.status_code, 401)

            # Alice uploads with XSS filename and spoofed SVG MIME header
            up_alice = alice.post(
                "/api/predict",
                headers={"Authorization": "Bearer tok_alice"},
                data={
                    "image": (io.BytesIO(sample), '"><img src=x onerror=alert(1)>.png', "image/svg+xml"),
                    "source": "upload",
                    "save_to_db": "true",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(up_alice.status_code, 200)
            alice_id = up_alice.get_json()["saved_id"]
            self.assertIsNotNone(alice_id)

            # MIME sniffing prevented: served MIME must be PIL-derived image/png + nosniff
            img_alice = alice.get(
                f"/api/uploads/{alice_id}/image",
                headers={"Authorization": "Bearer tok_alice"},
            )
            self.assertEqual(img_alice.status_code, 200)
            self.assertEqual(img_alice.mimetype, "image/png")
            self.assertEqual(img_alice.headers.get("X-Content-Type-Options"), "nosniff")

            # Bob cannot list, view, delete, or clear Alice's uploads
            bob_list = bob.get("/api/uploads", headers={"Authorization": "Bearer tok_bob"})
            self.assertEqual(bob_list.status_code, 200)
            self.assertEqual(bob_list.get_json()["count"], 0)
            self.assertEqual(
                bob.get(f"/api/uploads/{alice_id}/image", headers={"Authorization": "Bearer tok_bob"}).status_code,
                404,
            )
            self.assertEqual(
                bob.delete(f"/api/uploads/{alice_id}", headers={"Authorization": "Bearer tok_bob"}).status_code,
                404,
            )
            self.assertEqual(
                bob.post("/api/uploads/clear", headers={"Authorization": "Bearer tok_bob"}).get_json()["removed"],
                0,
            )

            # Alice's upload still exists
            self.assertEqual(
                alice.get("/api/uploads", headers={"Authorization": "Bearer tok_alice"}).get_json()["count"],
                1,
            )

            # Invalid ?limit= values must return 400 instead of 500
            for bad_limit in ("abc", "0", "-5"):
                bad_lim_resp = alice.get(
                    f"/api/uploads?limit={bad_limit}",
                    headers={"Authorization": "Bearer tok_alice"},
                )
                self.assertEqual(bad_lim_resp.status_code, 400)

        # 3. Require token:user_id format and non-empty tokens in prod when upload DB is enabled
        with _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="true",
            EMOTIX_DB_BACKEND="sqlite",
            EMOTIX_API_TOKENS="token_without_colon",
            EMOTIX_REDIS_URL=None,
        ):
            with self.assertRaises(ValueError):
                app_module.create_app()

        with _mini_redis_server() as redis_url, _temp_env(
            EMOTIX_ENV="production",
            SECRET_KEY="test-prod-secret-key-32bytes-min",
            EMOTIX_REDIS_URL=redis_url,
            EMOTIX_ENABLE_UPLOAD_DB="true",
            EMOTIX_DB_BACKEND="disabled",
            EMOTIX_API_TOKENS="tok_alice:alice",
        ):
            with self.assertRaises(RuntimeError):
                app_module.create_app()

        with _mini_redis_server() as redis_url, _temp_env(
            EMOTIX_ENV="production",
            SECRET_KEY="test-prod-secret-key-32bytes-min",
            EMOTIX_REDIS_URL=redis_url,
            EMOTIX_ENABLE_UPLOAD_DB="true",
            EMOTIX_DB_BACKEND="mongodb",
            EMOTIX_MONGO_URI=None,
            EMOTIX_API_TOKENS="",
        ):
            with self.assertRaises(RuntimeError):
                app_module.create_app()

    def test_frontend_js_has_no_innerhtml_xss_sink(self) -> None:
        js_code = (ROOT_DIR / "static" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", js_code)

    def test_invalid_base64_oversized_bytes_and_oversized_dimensions(self) -> None:
        import app as app_module

        with _temp_env(EMOTIX_ENV="development", EMOTIX_DEMO_FALLBACK="true", EMOTIX_REDIS_URL=None):
            test_app = app_module.create_app()
            test_app.extensions["emotix"]["limiter"].enabled = False
            client = test_app.test_client()

            self.assertEqual(
                client.post(
                    "/api/predict",
                    json={"image_base64": "not!!valid@@base64", "source": "camera"},
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/api/predict",
                    json={"image_base64": "data:text/plain;base64,SGVsbG8=", "source": "camera"},
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/api/predict",
                    data={"image": (io.BytesIO(b"plain text"), "bad.png"), "source": "upload"},
                    content_type="multipart/form-data",
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/api/predict",
                    data={"image": (io.BytesIO(b"0" * (10 * 1024 * 1024 + 1024)), "big.png")},
                    content_type="multipart/form-data",
                ).status_code,
                413,
            )

            # High-dimension PNG (>4096px) compresses small in bytes, must reject before NumPy
            huge_dim_bytes = _make_sample_png_bytes(4500, 4500)
            self.assertLess(len(huge_dim_bytes), 10 * 1024 * 1024)
            dim_resp = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(huge_dim_bytes), "huge_dim.png"), "source": "upload"},
                content_type="multipart/form-data",
            )
            self.assertEqual(dim_resp.status_code, 400)
            self.assertIn("exceed", dim_resp.get_json()["error"].lower())

    def test_shared_redis_rate_limiting_across_two_app_instances(self) -> None:
        import app as app_module

        with _mini_redis_server() as redis_url, _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_REDIS_URL=redis_url,
        ):
            app_one = app_module.create_app()
            app_two = app_module.create_app()
            c1 = app_one.test_client()
            c2 = app_two.test_client()

            b64 = base64.b64encode(_make_sample_png_bytes(48, 48)).decode()
            for idx in range(30):
                r1 = c1.post(
                    "/api/predict",
                    json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera"},
                    environ_base={"REMOTE_ADDR": "10.0.0.55"},
                )
                self.assertEqual(r1.status_code, 200, f"app1 req {idx + 1} failed")
                r2 = c2.post(
                    "/api/predict",
                    json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera"},
                    environ_base={"REMOTE_ADDR": "10.0.0.55"},
                )
                self.assertEqual(r2.status_code, 200, f"app2 req {idx + 1} failed")

            # 61st request across the two instances sharing Redis must return 429
            limited = c2.post(
                "/api/predict",
                json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera"},
                environ_base={"REMOTE_ADDR": "10.0.0.55"},
            )
            self.assertEqual(limited.status_code, 429)

            # /api/reset also enforces rate limit
            for _ in range(60):
                r = c1.post("/api/reset", environ_base={"REMOTE_ADDR": "10.0.0.77"})
                self.assertEqual(r.status_code, 200)
            self.assertEqual(
                c2.post("/api/reset", environ_base={"REMOTE_ADDR": "10.0.0.77"}).status_code,
                429,
            )

    def test_disabled_db_startup_health_headers_session_eviction_and_redis_503(self) -> None:
        import app as app_module

        # 1. Production startup succeeds with EMOTIX_ENABLE_UPLOAD_DB=false, EMOTIX_DB_BACKEND=disabled, no MongoDB
        with tempfile.TemporaryDirectory() as tmpdir, _mini_redis_server() as redis_url:
            dummy_model = _make_dummy_keras_model(Path(tmpdir) / "test_prod.keras")
            with _temp_env(
                EMOTIX_ENV="production",
                SECRET_KEY="test-prod-secret-key-32bytes-min",
                EMOTIX_REDIS_URL=redis_url,
                EMOTIX_ENABLE_UPLOAD_DB="false",
                EMOTIX_DB_BACKEND="disabled",
                EMOTIX_MONGO_URI=None,
                EMOTIX_MODEL_PATH=str(dummy_model),
                EMOTIX_MODEL_SHA256=None,
            ):
                prod_app = app_module.create_app()
                ext = prod_app.extensions["emotix"]
                self.assertIsNone(ext["db"])
                client = prod_app.test_client()

                # Health reports database disabled & not required
                health_resp = client.get("/api/health")
                health_json = health_resp.get_json()
                self.assertEqual(health_json["storage_backend"], "disabled")
                self.assertEqual(
                    health_json["checks"]["database"],
                    {"required": False, "backend": "disabled", "ok": True},
                )
                self.assertIn("Content-Security-Policy", health_resp.headers)
                self.assertEqual(health_resp.headers.get("X-Content-Type-Options"), "nosniff")

                # Active prediction allocates a session and sets Cache-Control: no-store
                pred_resp = client.post(
                    "/api/predict",
                    data={"image": (io.BytesIO(_make_sample_png_bytes(48, 48)), "ok.png"), "source": "upload"},
                    content_type="multipart/form-data",
                )
                self.assertEqual(pred_resp.status_code, 200)
                self.assertEqual(pred_resp.headers.get("Cache-Control"), "no-store, max-age=0")
                self.assertEqual(len(ext["session_store"]._sessions), 1)

                # 600 bot GET / or POST /api/reset calls without session must NOT allocate or evict active session
                anon_client = prod_app.test_client()
                for _ in range(600):
                    self.assertEqual(anon_client.get("/").status_code, 200)
                self.assertEqual(len(ext["session_store"]._sessions), 1)

                # Verify active user's session still retains its 1 prediction
                reset_resp = client.post("/api/reset")
                self.assertEqual(reset_resp.status_code, 200)
                self.assertEqual(reset_resp.headers.get("Cache-Control"), "no-store, max-age=0")
                self.assertEqual(reset_resp.get_json()["session_stats"]["total_predictions"], 0)

        # 2. If Redis drops after startup, /api/predict returns structured HTTP 503 instead of 500
        srv_cm = _mini_redis_server()
        redis_url = srv_cm.__enter__()
        try:
            with _temp_env(
                EMOTIX_ENV="development",
                EMOTIX_DEMO_FALLBACK="true",
                EMOTIX_REDIS_URL=redis_url,
                EMOTIX_ENABLE_UPLOAD_DB="false",
            ):
                app_redis = app_module.create_app()
        finally:
            srv_cm.__exit__(None, None, None)

        # Redis server is now shut down; request must fail safely with HTTP 503
        c_down = app_redis.test_client()
        b64 = base64.b64encode(_make_sample_png_bytes(48, 48)).decode()
        down_resp = c_down.post(
            "/api/predict",
            json={"image_base64": f"data:image/png;base64,{b64}", "source": "camera"},
        )
        self.assertEqual(down_resp.status_code, 503)
        self.assertIn("unavailable", down_resp.get_json()["error"].lower())
        self.assertEqual(down_resp.headers.get("Cache-Control"), "no-store, max-age=0")

    def test_fetch_model_atomic_download_and_sha256_verification(self) -> None:
        from scripts.fetch_model import compute_sha256, fetch_model

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_dir = tmp / "serve"
            src_dir.mkdir()
            artifact = src_dir / "emotix_cnn.keras"
            with zipfile.ZipFile(artifact, "w") as zf:
                zf.writestr("config.json", '{"model": "test"}')
            expected_sha = compute_sha256(artifact)

            handler = functools.partial(
                http.server.SimpleHTTPRequestHandler,
                directory=str(src_dir),
            )
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                dest = tmp / "out" / "emotix_cnn.keras"
                with self.assertRaises(ValueError):
                    fetch_model(
                        model_url=f"http://127.0.0.1:{port}/emotix_cnn.keras",
                        expected_sha256="0" * 64,
                        output_path=dest,
                    )
                self.assertFalse(dest.exists())

                downloaded = fetch_model(
                    model_url=f"http://127.0.0.1:{port}/emotix_cnn.keras",
                    expected_sha256=expected_sha,
                    output_path=dest,
                )
                self.assertTrue(downloaded.exists())
                self.assertEqual(compute_sha256(downloaded), expected_sha)
            finally:
                server.shutdown()
                server.server_close()

    def test_mongodb_never_falls_back_to_sqlite_and_enforces_ownership(self) -> None:
        from bson import ObjectId
        from emotix.database import MongoEmotixDatabase, create_database

        # Connection failure with EMOTIX_DB_BACKEND=mongodb must raise loudly, never fall back to SQLite
        with _temp_env(EMOTIX_DB_BACKEND="mongodb", EMOTIX_MONGO_URI=None):
            with self.assertRaises(RuntimeError):
                create_database()

        with _temp_env(EMOTIX_DB_BACKEND="mongodb", EMOTIX_MONGO_URI="mongodb://127.0.0.1:1"):
            with patch("pymongo.MongoClient") as mock_client:
                mock_client.return_value.admin.command.side_effect = RuntimeError("mongo unreachable")
                with self.assertRaises(RuntimeError):
                    create_database()

        class _FakeInsertResult:
            def __init__(self, inserted_id: ObjectId) -> None:
                self.inserted_id = inserted_id

        class _FakeDeleteResult:
            def __init__(self, count: int) -> None:
                self.deleted_count = count

        class _FakeCursor:
            def __init__(self, docs: list[dict]) -> None:
                self._docs = docs

            def sort(self, *_args, **_kwargs):
                return self

            def limit(self, n: int):
                return self._docs[:n]

        class _FakeCollection:
            def __init__(self) -> None:
                self.docs: list[dict] = []

            def insert_one(self, doc: dict):
                oid = ObjectId()
                stored = {"_id": oid, **doc}
                self.docs.insert(0, stored)
                return _FakeInsertResult(oid)

            def find(self, query: dict, projection: dict | None = None):
                out = []
                for d in self.docs:
                    if query.get("owner_id") and d.get("owner_id") != query["owner_id"]:
                        continue
                    item = dict(d)
                    if projection and projection.get("image_blob") == 0:
                        item.pop("image_blob", None)
                    out.append(item)
                return _FakeCursor(out)

            def find_one(self, query: dict, _projection: dict | None = None):
                for d in self.docs:
                    if d["_id"] == query["_id"] and d.get("owner_id") == query.get("owner_id"):
                        return d
                return None

            def delete_one(self, query: dict):
                before = len(self.docs)
                self.docs = [
                    d
                    for d in self.docs
                    if not (d["_id"] == query["_id"] and d.get("owner_id") == query.get("owner_id"))
                ]
                return _FakeDeleteResult(before - len(self.docs))

            def delete_many(self, query: dict):
                before = len(self.docs)
                self.docs = [d for d in self.docs if d.get("owner_id") != query.get("owner_id")]
                return _FakeDeleteResult(before - len(self.docs))

            def count_documents(self, query: dict) -> int:
                if "owner_id" in query:
                    return sum(1 for d in self.docs if d.get("owner_id") == query["owner_id"])
                return len(self.docs)

        mongo_db = MongoEmotixDatabase(collection=_FakeCollection())
        sample = _make_sample_png_bytes(48, 48)
        rec_id = mongo_db.save_upload(
            owner_id="alice",
            filename="mongo_face.png",
            mime_type="image/png",
            image_bytes=sample,
            expression="Happy",
            confidence=0.91,
            mode="cnn-inference",
            face_detected=True,
            processing_ms=12.4,
            probabilities={label: 0.1 for label in EMOTION_LABELS},
        )
        self.assertEqual(mongo_db.count_uploads(owner_id="alice"), 1)
        self.assertEqual(mongo_db.count_uploads(owner_id="bob"), 0)
        self.assertIsNone(mongo_db.get_upload_image(rec_id, owner_id="bob"))
        self.assertFalse(mongo_db.delete_upload(rec_id, owner_id="bob"))
        self.assertTrue(mongo_db.delete_upload(rec_id, owner_id="alice"))
        self.assertEqual(mongo_db.count_uploads(owner_id="alice"), 0)

    def test_index_hydrates_session_stats_consistently_and_enforces_csp(self) -> None:
        import json
        import re
        import app as app_module

        with _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="false",
            EMOTIX_DB_BACKEND="disabled",
            EMOTIX_REDIS_URL=None,
        ):
            flask_app = app_module.create_app()
            client = flask_app.test_client()

            sample = _make_sample_png_bytes(64, 64)
            pred_resp = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(sample), "face.png"), "source": "upload"},
                content_type="multipart/form-data",
            )
            self.assertEqual(pred_resp.status_code, 200)
            pred_payload = pred_resp.get_json()
            predicted_emotion = pred_payload["prediction"]["emotion"]

            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            html = page.get_data(as_text=True)

            # All 5 workspace views and primary controls exist
            for required_id in (
                'id="view-overview"',
                'id="view-upload"',
                'id="view-live"',
                'id="view-analytics"',
                'id="view-settings"',
                'id="btn-analyze-image"',
                'id="btn-cam-start"',
                'id="btn-cam-pause"',
                'id="btn-cam-stop"',
                'id="initial-session-stats"',
            ):
                self.assertIn(required_id, html)

            # Embedded JSON snapshot stays consistent with server totals and counts
            match = re.search(
                r'<script id="initial-session-stats" type="application/json">(.*?)</script>',
                html,
                re.DOTALL,
            )
            self.assertIsNotNone(match)
            snapshot = json.loads(match.group(1))
            self.assertEqual(snapshot["total_predictions"], 1)
            self.assertEqual(sum(snapshot["counts"].values()), 1)
            self.assertEqual(snapshot["counts"][predicted_emotion], 1)
            self.assertEqual(len(snapshot["recent_sessions"]), 1)

            # Strict CSP compatibility: no executable inline <script> or inline DOM event handlers
            inline_exec_scripts = re.findall(
                r'<script(?![^>]*src=)(?![^>]*type="application/json")[^>]*>', html
            )
            self.assertEqual(inline_exec_scripts, [])
            self.assertIsNone(
                re.search(r"<[^>]*\son(?:click|change|load|error|submit|input)\s*=", html, re.IGNORECASE)
            )

    def test_bug_hunt_security_concurrency_and_sanitization(self) -> None:
        import numpy as np
        import app as app_module
        from emotix.preprocessing import FacePreprocessor, FaceRegion

        # 1. Duplicate tokens in EMOTIX_API_TOKENS must be rejected
        with _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="true",
            EMOTIX_DB_BACKEND="sqlite",
            EMOTIX_API_TOKENS="dup_tok:alice,dup_tok:bob",
            EMOTIX_REDIS_URL=None,
        ):
            with self.assertRaises(ValueError):
                app_module.create_app()

        # 2. Cross-origin POST /api/reset blocked (403); source/filename sanitized; error paths redacted
        with tempfile.TemporaryDirectory() as tmpdir, _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="true",
            EMOTIX_DB_BACKEND="sqlite",
            EMOTIX_DB_PATH=str(Path(tmpdir) / "bh.db"),
            EMOTIX_API_TOKENS="tok_alice:alice",
            EMOTIX_REDIS_URL=None,
        ):
            test_app = app_module.create_app()
            client = test_app.test_client()

            evil_reset = client.post("/api/reset", headers={"Origin": "https://evil.example"})
            self.assertEqual(evil_reset.status_code, 403)

            b64 = base64.b64encode(_make_sample_png_bytes(48, 48)).decode()
            weird_src = client.post(
                "/api/predict",
                json={"image_base64": f"data:image/png;base64,{b64}", "source": {"nested": "x"}},
            )
            self.assertEqual(weird_src.status_code, 200)
            self.assertEqual(
                weird_src.get_json()["session_stats"]["recent_sessions"][0]["source"],
                "camera",
            )

            sample = _make_sample_png_bytes(48, 48)
            saved = client.post(
                "/api/predict",
                headers={"Authorization": "Bearer tok_alice"},
                data={
                    "image": (io.BytesIO(sample), "../../etc/passwd_<script>.png"),
                    "source": "upload",
                    "save_to_db": "true",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(saved.status_code, 200)
            listed = client.get("/api/uploads", headers={"Authorization": "Bearer tok_alice"})
            stored_name = listed.get_json()["uploads"][0]["filename"]
            self.assertNotIn("/", stored_name)
            self.assertNotIn("..", stored_name)
            self.assertNotIn("\r", stored_name)

        # 3. Concurrent SessionAnalytics + MoodSessionTracker access under multi-threading
        analytics = app_module.SessionAnalytics(max_entries=20)
        tracker = MoodSessionTracker()
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for step in range(40):
                    emo = EMOTION_LABELS[(idx + step) % len(EMOTION_LABELS)]
                    analytics.record(emo, 0.8, "demo-heuristic", "camera", True, 5.0)
                    tracker.record(emo, 0.8)
                    snap = analytics.snapshot()
                    assert snap["total_predictions"] >= sum(snap["counts"].values()) - 200
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(analytics.snapshot()["total_predictions"], 240)

        # 4. Out-of-bounds FaceRegion never crashes prepare_face_array if OpenCV is installed
        prep = FacePreprocessor()
        if prep.has_opencv:
            frame = np.zeros((48, 48, 3), dtype=np.uint8)
            tensor = prep.prepare_face_array(frame, FaceRegion(x=100, y=100, width=10, height=10))
            self.assertEqual(tensor.shape, (1, 48, 48, 1))

    def test_hardening_edge_cases_db_close_and_json_booleans(self) -> None:
        import app as app_module
        from emotix.config import _env_int
        from emotix.database import EmotixDatabase
        from emotix.train import train_model

        # 1. _env_int handles blank or invalid strings safely
        with _temp_env(EMOTIX_HISTORY_WINDOW="not_an_int"):
            self.assertEqual(_env_int("EMOTIX_HISTORY_WINDOW", 10), 10)
        with _temp_env(EMOTIX_HISTORY_WINDOW="0"):
            self.assertEqual(_env_int("EMOTIX_HISTORY_WINDOW", 10, minimum=1), 1)

        # 2. JSON string "false" for require_face must evaluate as False, not True
        with tempfile.TemporaryDirectory() as tmpdir, _temp_env(
            EMOTIX_ENV="development",
            EMOTIX_DEMO_FALLBACK="true",
            EMOTIX_ENABLE_UPLOAD_DB="false",
            EMOTIX_DB_BACKEND="disabled",
            EMOTIX_REDIS_URL=None,
        ):
            # Corrupt non-dict .metrics.json must not crash GET / or /api/health
            corrupt_model = _make_dummy_keras_model(Path(tmpdir) / "corrupt.keras")
            corrupt_model.with_suffix(".metrics.json").write_text("[]", encoding="utf-8")
            with _temp_env(EMOTIX_MODEL_PATH=str(corrupt_model)):
                test_app = app_module.create_app()
                client = test_app.test_client()
                self.assertEqual(client.get("/").status_code, 200)
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)
                self.assertIsNone(health.get_json()["training_metrics"])

                b64 = base64.b64encode(_make_sample_png_bytes(120, 120)).decode()
                res = client.post(
                    "/api/predict",
                    json={"image_base64": f"data:image/png;base64,{b64}", "require_face": "false"},
                )
                self.assertEqual(res.status_code, 200)
                self.assertIsNotNone(res.get_json()["prediction"])

                # Sec-Fetch-Site cross-site CSRF rejection without Origin
                csrf_resp = client.post(
                    "/api/reset",
                    headers={"Sec-Fetch-Site": "cross-site", "Referer": "https://evil.example/x"},
                )
                self.assertEqual(csrf_resp.status_code, 403)

            # 3. EmotixDatabase cleanly closes connections & supports close()
            db_inst = EmotixDatabase(db_path=Path(tmpdir) / "conn_test.db")
            self.assertTrue(db_inst.ping())
            db_inst.close()

            # 4. train_model fails fast when train_dir is missing
            with self.assertRaises(FileNotFoundError):
                train_model(
                    train_dir=Path(tmpdir) / "missing_train",
                    val_dir=Path(tmpdir),
                    output_path=Path(tmpdir) / "out.keras",
                    epochs=1,
                    batch_size=8,
                    learning_rate=1e-3,
                )


if __name__ == "__main__":
    unittest.main()
