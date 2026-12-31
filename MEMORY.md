# Project Memory (`MEMORY.md`)

This file preserves architectural decisions, conventions, model specifications, and operational context for the **Emotix** team and AI coding assistants.

---

## 1. Core Decisions & Architecture

- **Framework Choice**: TensorFlow/Keras for the 4-block CNN (`src/emotix/model.py`), headless/standard OpenCV Haar Cascades for face detection (`src/emotix/preprocessing.py`), and Flask + Gunicorn for the web console and REST API (`app.py`).
- **Input Standard**: `48×48` single-channel grayscale images normalized to `[0.0, 1.0]`, matching the standard FER-2013 taxonomy.
- **Emotion Taxonomy (7 Classes)** (`src/emotix/config.py`):
  `("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")` — kept in alphabetical order to match Keras `flow_from_directory` and `notebooks/fer-2023.ipynb`.
- **Trained Model Performance (`models/emotix_cnn.keras`)**:
  - Dataset: FER-2013 (`25,837` train / `2,872` validation / `7,178` held-out test images, `48×48` grayscale).
  - Final Evaluation (stopped via `EarlyStopping` at Epoch 42, best weights from Epoch 34): **`68.49%` validation accuracy** (`val_loss: 0.8788`), **`67.85%` held-out test accuracy** (`test_loss: 0.8932`).
- **Lazy Heavy Imports**: `tensorflow` and `cv2` are imported inside functions/methods rather than at module top level so tests and tooling remain lightweight.
- **Strict Production Mode (`EMOTIX_ENV=production`)**:
  - `EMOTIX_DEMO_FALLBACK` is forbidden (`false`), `CNN_model.h5` legacy fallback is disabled, and `EMOTIX_MODEL_SHA256` is verified both at download (`scripts/fetch_model.py`) and model load (`src/emotix/predictor.py`).
  - `SECRET_KEY` and `EMOTIX_REDIS_URL` (`redis://` or `rediss://`) are mandatory at startup (`memory://` fallback is disabled in production).

---

## 2. Application Features & Responsible Scope

- **Visible Expression Classification Only**: Outputs represent predicted visible facial configurations across 7 classes and do not reveal or verify a person's internal emotional or psychological state. No mental-health inference or crisis alerting is performed.
- **Optional Expression-Matched Music (`src/emotix/actions.py`)**:
  `MOOD_PLAYLISTS` maps each visible expression class to curated genre/BPM suggestions; `MoodSessionTracker` maintains a bounded per-session `expression_window` (`window_samples`, `recent_expressions`, `expression_counts`).
- **Privacy & Storage Defaults**:
  - Raw camera frames (`source="camera"`) are never persisted.
  - `EMOTIX_ENABLE_UPLOAD_DB` defaults to `false` and `EMOTIX_DB_BACKEND` defaults to `disabled` in `render.yaml`. If upload storage is explicitly enabled, Bearer token auth (`EMOTIX_API_TOKENS` in `token:user_id` format) and per-`owner_id` filtering are enforced.

---

## 3. Environment & Runtime Gotchas

- **Python Path**: Set `PYTHONPATH=src` when invoking `python -m emotix.train` or `python -m emotix.camera`. `app.py` inserts `src/` into `sys.path` automatically.
- **Large Files**: Model weights (`models/*.keras`, `models/*.h5`) and raw datasets (`data/raw/`, `*.csv`, `*.zip`, `*.db`) are gitignored. Never commit datasets, weights, or `.env.*` secrets to Git.
- **Browser Webcam**: `navigator.mediaDevices.getUserMedia` requires `127.0.0.1`, `localhost`, or `HTTPS` (Render provides TLS automatically).
- **Render Memory**: TensorFlow 2.18 + the `56 MB` `.keras` model uses `~636 MiB` RSS; `render.yaml` specifies `plan: standard` (2 GB RAM) and Gunicorn `--workers 1 --threads 4`.
