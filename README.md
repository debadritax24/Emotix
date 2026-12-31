# EMOTIX — Visible Facial-Expression Classification Workbench

Real-time visible facial-expression classification powered by a 4-block Convolutional Neural Network (CNN) trained on 48×48 grayscale FER-2013 facial images across 7 classes (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`), paired with a dark optical-instrument web workbench and hardened Flask API.

**Live Application:** [https://emotix-tm0f.onrender.com/](https://emotix-tm0f.onrender.com/)  
**Health Endpoint:** `https://emotix-tm0f.onrender.com/api/health`

---

## Core Capabilities

- **Image Analysis (Primary Workspace)**: Drag-and-drop, file browse, and clipboard paste (`Ctrl+V`) image inspection with OpenCV Haar face ROI overlay, pixel coordinates `(x, y) w×h`, inference latency, runner-up margin (`+pts`), and ranked 7-class softmax probabilities.
- **Live Detection (Primary Workspace)**: Consent-gated webcam viewfinder with Start, Pause/Resume, Stop, and Single-Frame capture controls, genuine Haar face ROI tracking, and automatic `MediaStream` cleanup on navigation or page unload.
- **Overview & Session Analytics**: Server-hydrated session telemetry across reloads with SVG expression distribution charts, chronological confidence trend plots, on-disk `.metrics.json` model reporting, JSON export, and two-step reset confirmation.
- **Settings**: Local browser preference persistence (`localStorage` for camera consent, polling interval, and ROI overlay) cleanly separated from read-only backend model/runtime configuration.

---

## System Architecture

```
Browser Workbench (templates/index.html, static/style.css, static/app.js)
  ├─ Precision darkroom UI · Strict CSP (script-src 'self', zero innerHTML)
  └─ Consent-gated webcam capture · Transient image inspection
        │
        ▼
HTTP & Security Layer (app.py, src/emotix/security.py, src/emotix/session.py)
  ├─ Same-origin enforcement for state-changing /api/* calls (403 on untrusted Origin)
  ├─ PIL image/dimension/pixel validation (10 MB, 4096×4096, 16M px) + Cache-Control: no-store
  ├─ Redis-backed rate limiting (60/min) with 503 fail-safe on backend drop
  └─ Thread-safe bounded LRU SessionAnalytics / SessionStateStore (RLock)
        │
        ▼
Computer Vision & Inference (src/emotix/preprocessing.py, model.py, predictor.py)
  ├─ Thread-locked OpenCV multi-pass Haar + CLAHE ROI detection (48×48×1, [0, 1])
  ├─ 4-block Keras CNN (64 → 128 → 256 → 512 Conv2D + Dense 512 → 256 → Softmax 7)
  └─ compile=False + post-warmup GC · Strict prod SHA-256 verification (no heuristic fallback)
```

---

## Project Structure

```
Emotix/
├── app.py                        # Flask entry point, HTTP routes & middlewares
├── pyproject.toml                # Package build metadata & pytest configuration
├── requirements.txt              # Local development & training dependencies
├── requirements-prod.txt         # Pinned production runtime dependencies
├── Dockerfile                    # Python 3.12-slim non-root container image
├── .dockerignore                 # Build context exclusions (datasets, weights, secrets)
├── render.yaml                   # Render Free Docker + Key Value (Redis) Blueprint
├── .env.example                  # Documented environment variable template
├── .gitignore                    # Exclusions for .env.*, datasets, weights & local DBs
├── CONTRIBUTING.md               # Contributor guidelines
├── LICENSE                       # MIT License
├── MEMORY.md                     # Architectural decisions & operational conventions
├── README.md                     # Project overview, setup, API & verification guide
├── .github/
│   └── workflows/
│       └── ci.yml                # Python 3.12 compileall + pytest CI pipeline
├── src/
│   └── emotix/
│       ├── __init__.py           # Package version metadata
│       ├── config.py             # Emotion labels, colors, hyperparameters & thresholds
│       ├── model.py              # 4-block Keras CNN architecture definition
│       ├── preprocessing.py      # Thread-safe Haar Cascade ROI detection & 48×48 tensor prep
│       ├── predictor.py          # Unified CNN inference engine (compile=False) + dev fallback
│       ├── session.py            # Thread-safe SessionAnalytics & bounded SessionStateStore
│       ├── security.py           # Image/base64 validation, token parser, Redis & CSP helpers
│       ├── actions.py            # Thread-safe MoodSessionTracker & curated playlists
│       ├── database.py           # Optional token-authenticated SQLite/MongoDB upload store
│       ├── train.py              # CLI model training pipeline
│       └── camera.py             # Standalone OpenCV desktop webcam runner
├── scripts/
│   ├── fetch_model.py            # Atomic SHA-256-verified .keras artifact downloader
│   └── prepare_split.py          # Dataset train/validation split helper
├── templates/
│   └── index.html                # 5-view Precision Optical Instrument HTML template
├── static/
│   ├── style.css                 # Responsive dark optical design system
│   └── app.js                    # CSP-safe vanilla JS controller (zero innerHTML)
├── tests/
│   └── test_emotix.py            # Unit, security, concurrency, CI & hydration test suite
├── docs/
│   ├── ARCHITECTURE.md           # CNN layers, preprocessing & backend module design
│   ├── DATASET_AND_TRAINING.md   # FER-2013 setup & training guide
│   ├── PITCH.md                  # Demo walkthrough & scope overview
│   ├── PRODUCTION_DEPLOYMENT.md  # Docker build, Render Blueprint & troubleshooting runbook
│   └── assets/                   # Training curves & confusion matrix figures
├── notebooks/
│   └── fer-2023.ipynb            # Exploratory FER-2013 training & evaluation notebook
├── models/
│   ├── .gitkeep
│   ├── emotix_cnn.keras          # Trained CNN checkpoint (gitignored)
│   └── emotix_cnn.metrics.json   # Recorded training & validation metrics
└── data/
    └── .gitkeep                  # Placeholder for untracked local datasets (data/raw/)
```

---

## Quickstart (Local Development)

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run the Web Workbench

```bash
PYTHONPATH=src python app.py
```

Open `http://127.0.0.1:5000` in your browser (`127.0.0.1`, `localhost`, or `HTTPS` is required by browsers for webcam access).

> **Note:** Outside production, if `models/emotix_cnn.keras` is absent and `EMOTIX_DEMO_FALLBACK=true`, Emotix falls back to `demo-heuristic` mode for local testing and CI. When `EMOTIX_ENV=production`, heuristic and legacy `.h5` fallbacks are strictly disabled, `SECRET_KEY` and `EMOTIX_REDIS_URL` are mandatory, and model SHA-256 verification runs if configured.

### 3. Train on FER-2013

Place your dataset under `data/raw/{train,val,test}/<emotion>/` (see [docs/DATASET_AND_TRAINING.md](docs/DATASET_AND_TRAINING.md)) and run:

```bash
PYTHONPATH=src python -m emotix.train --epochs 50 --batch-size 32 --lr 0.00054
```

### Benchmark Metrics (`models/emotix_cnn.keras`)

- **FER-2013 Evaluation** (`EarlyStopping` Epoch 42, best weights Epoch 34):
  - Validation Accuracy (`2,872` images): **`68.49%`** (`val_loss: 0.8788`)
  - Held-Out Test Accuracy (`7,178` images): **`67.85%`** (`test_loss: 0.8932`)
- **Baseline Notebook (`notebooks/fer-2023.ipynb`, 75 epochs)**:
  - Train Accuracy: `72.20%` | Validation Accuracy: `63.60%`

![Training Curves](docs/assets/training_curves.png)
![Confusion Matrix](docs/assets/confusion_matrix.png)

### 4. Standalone OpenCV Webcam Runner

```bash
PYTHONPATH=src python -m emotix.camera --camera 0
```

Press `q` to quit.

---

## API Reference

| Method | Endpoint | Rate Limit | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Renders the 5-view workbench and embeds read-only session JSON hydration |
| `GET` | `/api/health` | — | Stateless readiness check (`200` when CNN, Redis, and DB are ready; `503` otherwise) |
| `POST` | `/api/predict` | `60/min` | Accepts multipart `image` or JSON `{"image_base64": "..."}` and returns 7-class predictions |
| `POST` | `/api/reset` | `60/min` | Resets only the caller's isolated in-memory session analytics and expression window |

*(Upload persistence routes under `/api/uploads*` remain disabled (`404`) by default via `EMOTIX_ENABLE_UPLOAD_DB=false`.)*

---

## Verification & Quality Checks

```bash
node --check static/app.js
python -m compileall -q app.py src scripts tests
PYTHONPATH=src pytest -v
```

For containerized production setup (`Dockerfile`, `scripts/fetch_model.py`, and the Render Free Blueprint in [render.yaml](file:///home/debdritax24/Documents/Emotix/render.yaml)), see [docs/PRODUCTION_DEPLOYMENT.md](docs/PRODUCTION_DEPLOYMENT.md).

---

## Responsible Use Notice

EMOTIX classifies **visible facial expressions** (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`) from pixel patterns. Model outputs do **not** establish or verify internal feelings, mental health, or psychological state, and must not be used for clinical assessment or automated high-stakes decisions. Raw webcam frames are processed transiently in memory and are never persisted.
