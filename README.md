# Emotix — CNN Visible Facial-Expression Recognition

Real-time visible facial-expression classification using a Convolutional Neural Network (CNN) trained on 48×48 grayscale FER-2013 facial images across 7 classes (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`), paired with an AI vision console, per-session analytics, and optional expression-matched music suggestions.

---

## Overview & Capabilities

EMOTIX detects faces in live browser camera frames or uploaded images, preprocesses the facial region of interest into a 48×48 grayscale tensor, and runs a 4-block CNN classifier to output 7-class probability scores:

- **Live Detection**: Consent-based browser webcam stream with bounding-box and optional facial-landmark overlays, no-face detection, and per-frame latency telemetry.
- **Image Analysis**: Drag-and-drop and file-upload inference with strict size/dimension/MIME validation (`10 MB`, `4096×4096`, PIL format verification).
- **Session Analytics**: Per-browser-session visible expression distribution charts and processing statistics built strictly from observed predictions.
- **Optional Expression-Matched Music Suggestions**: Curated playlist and BPM suggestions mapped to the predicted visible expression label (`src/emotix/actions.py`).

---

## System Architecture

```
Camera / Image Upload
        │
        ▼
Face Detection & Preprocessing (src/emotix/preprocessing.py)
  ├─ Multi-pass OpenCV Haar Cascade ROI detection + CLAHE contrast normalization
  ├─ Grayscale conversion (no global equalization on CNN ROI)
  └─ Resize to 48×48 + normalize [0, 1]
        │
        ▼
4-Block CNN Classifier (src/emotix/model.py & src/emotix/predictor.py)
  ├─ Conv2D (64 → 128 → 256 → 512) + BatchNorm + MaxPool + Dropout
  ├─ Dense (512 → 256) + Softmax (7 FER-2013 classes)
  └─ Local dev/CI fallback only when EMOTIX_DEMO_FALLBACK=true (forbidden in production)
        │
        ▼
Console & API Layer (app.py)
  ├─ Per-session analytics (isolated by signed session cookie)
  ├─ Redis-backed rate limiting (60 requests/minute on API endpoints)
  └─ Ephemeral in-memory image processing (EMOTIX_ENABLE_UPLOAD_DB=false by default)
```

---

## Project Structure

```
Emotix/
├── app.py                        # Flask AI vision console & REST API
├── Dockerfile                    # Python 3.12-slim non-root production image
├── render.yaml                   # Render Docker Blueprint (Singapore, Standard 2 GB)
├── pyproject.toml                # Package metadata
├── requirements.txt              # Development & training dependencies
├── requirements-prod.txt         # Pinned production-only dependencies
├── MEMORY.md                     # Project memory, decisions & conventions
├── CONTRIBUTING.md               # Contributor workflow
├── LICENSE                       # MIT License
├── .env.example                  # Environment variable template
├── notebooks/
│   └── fer-2023.ipynb            # Kaggle FER-2013 training & evaluation notebook
├── docs/
│   ├── ARCHITECTURE.md           # CNN & pipeline design
│   ├── DATASET_AND_TRAINING.md   # FER-2013 setup & training guide
│   ├── PITCH.md                  # Demo overview & script
│   ├── PRODUCTION_DEPLOYMENT.md  # Docker + Render deployment runbook
│   └── assets/                   # Extracted training curves & confusion matrix
├── scripts/
│   ├── fetch_model.py            # Atomic SHA-256-verified model downloader
│   └── prepare_split.py          # Train/validation split helper
├── src/emotix/
│   ├── __init__.py
│   ├── config.py                 # Labels, colors, hyperparameters, thresholds
│   ├── model.py                  # Keras 4-block CNN definition
│   ├── preprocessing.py          # Face detection & 48x48 normalization
│   ├── predictor.py              # Unified CNN + dev-only fallback predictor
│   ├── actions.py                # Expression-matched music suggestions
│   ├── database.py               # Optional authenticated SQLite/MongoDB upload storage
│   ├── train.py                  # CLI training script
│   └── camera.py                 # OpenCV real-time webcam runner
├── templates/index.html          # Dark AI vision console UI
├── static/
│   ├── style.css
│   └── app.js
└── tests/
    └── test_emotix.py            # Unit, security & deployment tests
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

### 2. Run the Web Console

```bash
PYTHONPATH=src python app.py
```

Open `http://127.0.0.1:5000` in your browser to use **Live Detection** or **Image Analysis**.

> **Note**: Outside production, if `models/emotix_cnn.keras` is absent and `EMOTIX_DEMO_FALLBACK=true`, Emotix falls back to a deterministic heuristic mode (`demo-heuristic`) for local development and CI. In production (`EMOTIX_ENV=production`), fallback is forbidden and startup fails loudly if the verified CNN artifact cannot load.

### 3. Train the CNN on FER-2013

Place your dataset under `data/raw/train/<emotion>/`, `data/raw/val/<emotion>/`, and `data/raw/test/<emotion>/` (see [docs/DATASET_AND_TRAINING.md](docs/DATASET_AND_TRAINING.md)), then run:

```bash
PYTHONPATH=src python -m emotix.train --epochs 50 --batch-size 32 --lr 0.00054
```

Trained weights are saved to `models/emotix_cnn.keras` along with `models/emotix_cnn.metrics.json`.

### Trained Model Results

- **Trained Checkpoint (`models/emotix_cnn.keras`, Epoch 42 early stop, best Epoch 34)**:
  - Validation Accuracy (`2,872` images): **`68.49%`** (`val_loss: 0.8788`)
  - Held-Out Test Accuracy (`7,178` images): **`67.85%`** (`test_loss: 0.8932`)
- **Baseline Notebook (`notebooks/fer-2023.ipynb`, 75 epochs)**:
  - Train Accuracy: `72.20%` | Validation Accuracy: `63.60%`

![Training Curves](docs/assets/training_curves.png)
![Confusion Matrix](docs/assets/confusion_matrix.png)

### 4. Run Real-Time OpenCV Webcam Mode

```bash
PYTHONPATH=src python -m emotix.camera --camera 0
```

Press `q` to exit.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | AI vision console UI |
| `GET` | `/api/health` | Read-only readiness check (`200` when CNN & required deps are ready, `503` otherwise) |
| `POST` | `/api/predict` | Accepts multipart `image` or JSON `{"image_base64": "..."}` (`60/min` rate limit) |
| `POST` | `/api/reset` | Resets only the caller's in-memory session analytics (`60/min` rate limit) |

*(Optional `/api/uploads*` endpoints are disabled by default via `EMOTIX_ENABLE_UPLOAD_DB=false` and return `404`.)*

---

## Running Tests

```bash
python -m compileall -q app.py src scripts tests
PYTHONPATH=src pytest -v
```

For production Docker and Render deployment instructions, see [docs/PRODUCTION_DEPLOYMENT.md](docs/PRODUCTION_DEPLOYMENT.md).

---

## Responsible Use Notice

EMOTIX classifies **visible facial expressions** (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`) from facial image patterns. Predicted visible expressions **do not** reveal or verify a person's actual internal emotional, mental, or psychological condition, and must not be used for clinical assessment, mental-health inference, or high-stakes automated decisions. Raw camera frames are processed transiently in memory and are never persisted.
