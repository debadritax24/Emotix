# Emotix — CNN Facial Expression & Emotion Recognition

> **Hackathon Project**: Real-time facial expression analysis using a Convolutional Neural Network (CNN) to extract facial physiological cues, predict emotional states, power mood-based music recommendations, and surface proactive mental-health wellness check-ins.

---

## Problem Statement

Recognizing facial expressions allows software and AI systems to understand human emotional states—happy, sad, angry, fearful, surprised, disgusted, or neutral—just as humans do. By scanning a person's image through a camera and correlating facial features with a trained dataset, AI applications can respond empathetically in real time:

- **Mental Health & Crisis Support**: Detecting sustained patterns of emotional distress (`Sad`, `Fear`, `Angry`) over a sliding window and surfacing supportive grounding exercises and crisis helpline resources.
- **Mood-Based Music Recommendation**: Dynamically matching playlists, genres, and tempos (BPM) to the user's detected emotional state.
- **Adaptive Human-Computer Interaction**: Providing emotion-aware feedback loops for tutoring, wellness, and accessibility tools.

---

## System Architecture

```
Camera / Image Upload
        │
        ▼
Face Detection & Preprocessing (src/emotix/preprocessing.py)
  ├─ OpenCV Haar Cascade frontal-face ROI crop
  ├─ Grayscale conversion + histogram equalization
  └─ Resize to 48×48 + normalize [0, 1]
        │
        ▼
4-Block CNN Classifier (src/emotix/model.py)
  ├─ Conv2D (64 → 128 → 256 → 512) + BatchNorm + MaxPool + Dropout
  ├─ Dense (512 → 256) + Softmax (7 FER-2013 classes)
  └─ Fallback: deterministic demo heuristic when weights aren't trained yet
        │
        ▼
Downstream AI Action Engine (src/emotix/actions.py)
  ├─ MoodSessionTracker (sliding window distress ratio monitor)
  ├─ Mood-Based Music Recommender (MOOD_PLAYLISTS)
  └─ Wellness Check-In & Helpline Alerting
```

---

## Project Structure

```
Emotix/
├── app.py                        # Flask web dashboard & REST API
├── pyproject.toml                # Package metadata
├── requirements.txt              # Python dependencies
├── MEMORY.md                     # Project memory, decisions, & conventions
├── CONTRIBUTING.md               # Hackathon contributor workflow
├── LICENSE                       # MIT License
├── .env.example                  # Environment variable template
├── notebooks/
│   └── fer-2023.ipynb            # Kaggle FER-2013 training & evaluation notebook
├── docs/
│   ├── ARCHITECTURE.md           # Deep dive into CNN & pipeline design
│   ├── DATASET_AND_TRAINING.md   # FER-2013 setup & training guide
│   ├── PITCH.md                  # Hackathon pitch & live demo script
│   └── assets/                   # Extracted training curves & confusion matrix
├── src/emotix/
│   ├── __init__.py
│   ├── config.py                 # Labels, colors, hyperparameters, thresholds
│   ├── model.py                  # Keras 4-block CNN definition
│   ├── preprocessing.py          # Face detection & 48x48 normalization
│   ├── predictor.py              # Unified CNN + demo-heuristic predictor
│   ├── actions.py                # Music recommender & distress monitor
│   ├── train.py                  # CLI training script
│   └── camera.py                 # OpenCV real-time webcam runner
├── templates/index.html          # Interactive web dashboard
├── static/
│   ├── style.css
│   └── app.js
└── tests/
    └── test_emotix.py            # Unit tests
```

---

## Quickstart

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run the Web Dashboard

```bash
python app.py
```

Open `http://localhost:5000` in your browser to use **Live Camera** or **Upload Image** mode.

> **Note**: If `models/emotix_cnn.keras` has not been trained yet and `EMOTIX_DEMO_FALLBACK=true`, Emotix automatically runs in **Demo Heuristic Mode** so you can test the UI, API, music engine, and wellness monitor immediately.

### 3. Train the CNN on FER-2013

Place your dataset under `data/raw/train/<emotion>/` and `data/raw/test/<emotion>/` (see [docs/DATASET_AND_TRAINING.md](docs/DATASET_AND_TRAINING.md)), then run:

```bash
PYTHONPATH=src python -m emotix.train --epochs 50 --batch-size 64
```

Trained weights are saved to `models/emotix_cnn.keras` along with `models/emotix_cnn.metrics.json`. (If you already have `CNN_model.h5` from [notebooks/fer-2023.ipynb](notebooks/fer-2023.ipynb), place it in `models/CNN_model.h5` and `EmotionPredictor` will load it automatically.)

### Baseline Notebook Results (`notebooks/fer-2023.ipynb`)

- **Dataset**: FER-2013 (`28,709` training / `7,178` test images, `48×48` grayscale)
- **Train Accuracy**: `72.20%` | **Validation Accuracy**: `63.60%` (75 epochs)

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
| `GET` | `/` | Interactive web dashboard |
| `GET` | `/api/health` | Service status, model mode, and emotion labels |
| `POST` | `/api/predict` | Accepts multipart `image` or JSON `{"image_base64": "..."}` |
| `POST` | `/api/reset` | Resets the sliding-window wellness monitor |

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Ethical & Safety Note

Emotix's distress monitor is designed as an **assistive wellness check-in tool**, not a clinical diagnostic or medical device. When sustained distress is detected, it surfaces non-intrusive grounding prompts and verified crisis support resources.
