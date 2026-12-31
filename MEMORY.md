# Project Memory (`MEMORY.md`)

This file preserves architectural decisions, module conventions, model specifications, and operational context for **Emotix** maintenance and AI coding assistants.

---

## 1. Core Decisions & Modular Architecture

- **Backend Entry & Separation of Concerns**:
  - [app.py](file:///home/debdritax24/Documents/Emotix/app.py): Thin Flask application factory, HTTP routes, security middlewares (`enforce_same_origin_mutations`, `apply_security_headers`), and WSGI export (`app`).
  - [src/emotix/security.py](file:///home/debdritax24/Documents/Emotix/src/emotix/security.py): Image byte/dimension/pixel validation (`10 MB`, `4096×4096`, `16M px`), base64 parsing, filename sanitization, `EMOTIX_API_TOKENS` parsing, Redis ping validation, and CSP headers.
  - [src/emotix/session.py](file:///home/debdritax24/Documents/Emotix/src/emotix/session.py): Thread-safe `SessionAnalytics` (`RLock`) and bounded LRU `SessionStateStore` (`MAX_SESSIONS = 512`).
  - [src/emotix/model.py](file:///home/debdritax24/Documents/Emotix/src/emotix/model.py) & [src/emotix/predictor.py](file:///home/debdritax24/Documents/Emotix/src/emotix/predictor.py): 4-block CNN (`64 → 128 → 256 → 512`), `compile=False` + warmup `gc.collect()`, and dynamic `EMOTIX_MODEL_PATH` resolution.
  - [src/emotix/preprocessing.py](file:///home/debdritax24/Documents/Emotix/src/emotix/preprocessing.py): Thread-locked OpenCV multi-pass Haar Cascade + CLAHE ROI detection, clamped rescaled bounding boxes, and `48×48×1` normalization.
- **Input Standard**: `48×48` single-channel grayscale images normalized to `[0.0, 1.0]`, matching FER-2013.
- **Emotion Taxonomy (7 Classes)** (`src/emotix/config.py`):
  `("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")` — kept in alphabetical order to match Keras `flow_from_directory` and `notebooks/fer-2023.ipynb`.
- **Trained Model Performance (`models/emotix_cnn.keras`)**:
  - Dataset: FER-2013 (`25,837` train / `2,872` validation / `7,178` held-out test images, `48×48` grayscale).
  - Final Evaluation (`EarlyStopping` Epoch 42, best weights Epoch 34): **`68.49%` validation accuracy** (`val_loss: 0.8788`), **`67.85%` held-out test accuracy** (`test_loss: 0.8932`).
- **Lazy Heavy Imports**: `tensorflow` and `cv2` are imported inside methods rather than at module top level so test discovery and tooling stay fast.
- **Strict Production Mode (`EMOTIX_ENV=production`)**:
  - `EMOTIX_DEMO_FALLBACK` is forbidden (`false`), `CNN_model.h5` fallback is disabled, and `EMOTIX_MODEL_SHA256` is verified at download ([scripts/fetch_model.py](file:///home/debdritax24/Documents/Emotix/scripts/fetch_model.py)) and model load ([src/emotix/predictor.py](file:///home/debdritax24/Documents/Emotix/src/emotix/predictor.py)).
  - `SECRET_KEY` and `EMOTIX_REDIS_URL` (`redis://` or `rediss://`) are mandatory at startup (`memory://` fallback is disabled).

---

## 2. Frontend Workbench & Responsible Scope

- **UI Architecture ([templates/index.html](file:///home/debdritax24/Documents/Emotix/templates/index.html), [static/style.css](file:///home/debdritax24/Documents/Emotix/static/style.css), [static/app.js](file:///home/debdritax24/Documents/Emotix/static/app.js))**:
  - Precision Optical Instrument dark slate UI prioritizing **Image Analysis** and **Live Detection**, backed by **Overview**, **Analytics**, and **Settings**.
  - Strict CSP compliance (`script-src 'self'`, zero executable inline `<script>`, zero `innerHTML`, zero synthetic landmark dots).
  - Server `session_stats` hydrated safely via `<script id="initial-session-stats" type="application/json">` so Overview and Analytics stay consistent across reloads without polluting `/api/health`.
- **Visible Expression Classification Only**: Outputs describe visible facial expression classes and never claim to verify internal feelings or psychological states. No mental-health inference or crisis alerting exists.
- **Privacy & Storage Defaults**:
  - Raw camera frames (`source="camera"`) are never persisted.
  - `EMOTIX_ENABLE_UPLOAD_DB=false` and `EMOTIX_DB_BACKEND=disabled` in [render.yaml](file:///home/debdritax24/Documents/Emotix/render.yaml).

---

## 3. Environment & Runtime Notes

- **Python Path**: [pyproject.toml](file:///home/debdritax24/Documents/Emotix/pyproject.toml) sets `pythonpath = ["src"]` for pytest; set `PYTHONPATH=src` when running `python -m emotix.train` or `python -m emotix.camera`. `app.py` inserts `src/` automatically.
- **Large Files**: Model weights (`models/*.keras`, `models/*.h5`) and raw datasets (`data/raw/`, `*.csv`, `*.zip`, `*.db`) are gitignored. Never commit datasets, weights, or `.env.*` secrets.
- **Render Blueprint (`render.yaml`)**: Deployed at [https://emotix-tm0f.onrender.com/](https://emotix-tm0f.onrender.com/). Configured with target monthly cost `$0` (`plan: free` Docker web service + free `keyvalue` Redis in `singapore`). Note that full `tensorflow==2.18.1` + the 56 MB CNN uses ~660–746 MiB RSS locally (`compile=False`), exceeding Render Free's 512 MB RAM ceiling if unreduced via a lighter inference runtime (e.g. `tflite-runtime`) or higher-memory plan.
