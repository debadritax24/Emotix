# Project Memory (`MEMORY.md`)

This file preserves architectural decisions, conventions, model specifications, and operational context for the **Emotix** hackathon team and AI coding assistants.

---

## 1. Core Decisions & Architecture

- **Framework Choice**: TensorFlow/Keras for the 4-block CNN (`src/emotix/model.py`), OpenCV Haar Cascade for frontal face detection (`src/emotix/preprocessing.py`), and Flask for the web dashboard and JSON API (`app.py`).
- **Input Standard**: `48×48` single-channel grayscale images normalized to `[0.0, 1.0]`, matching the standard FER-2013 taxonomy.
- **Emotion Taxonomy (7 Classes)** (`src/emotix/config.py`):
  `("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")` — kept in alphabetical order to match Keras `flow_from_directory` and `notebooks/fer-2023.ipynb` (`CNN_model.h5`).
- **Baseline Experiment (`notebooks/fer-2023.ipynb`)**:
  - Dataset: FER-2013 (`28,709` train images, `7,178` test images, `48×48` grayscale).
  - Baseline CNN (`2,622,279` params, 75 epochs, `Adam(lr=1e-4)`): **72.20% train accuracy** (`loss: 0.7858`), **63.60% validation accuracy** (`loss: 0.9884`).
  - `EmotionPredictor` automatically loads `models/emotix_cnn.keras` or `models/CNN_model.h5` if present.
- **Lazy Heavy Imports**: `tensorflow` and `cv2` are imported inside functions/methods rather than at module top level. This allows unit tests, config inspection, and lightweight API environments to import `emotix` cleanly even when GPU/ML wheels are absent.
- **Demo Heuristic Fallback**: `EmotionPredictor` (`src/emotix/predictor.py`) checks for `models/emotix_cnn.keras`. If missing and `EMOTIX_DEMO_FALLBACK=true`, it runs a deterministic PIL-based luminance/contrast heuristic and labels responses `"mode": "demo-heuristic"` so the hackathon demo never crashes on a fresh clone.

---

## 2. Downstream AI Application Logic

- **Mood-Based Music (`src/emotix/actions.py`)**:
  `MOOD_PLAYLISTS` maps each of the 7 emotions to a curated vibe, genre, and 3 tracks with BPM metadata.
- **Distress & Wellness Monitor (`MoodSessionTracker`)**:
  - Tracks a sliding window of `EMOTIX_DISTRESS_WINDOW` (default `10`) predictions with confidence `>= 0.35`.
  - Distress emotions are defined as `DISTRESS_EMOTIONS = {"Sad", "Fear", "Angry"}`.
  - Triggers `alert_triggered = True` when at least `max(3, window // 2)` samples are recorded and `distress_ratio >= EMOTIX_DISTRESS_RATIO` (default `0.7`).
  - Returns `WELLNESS_SUPPORT_RESOURCES` containing box breathing guidance and international crisis helplines.

---

## 3. Environment & Runtime Gotchas

- **Python Path**: When running modules directly (`python -m emotix.train` or `python -m emotix.camera`), set `PYTHONPATH=src` or install in editable mode via `pip install -e .`. `app.py` inserts `src/` into `sys.path` automatically.
- **Large Files**: Model weights (`models/*.keras`, `models/*.h5`) and raw datasets (`data/raw/`, `*.csv`, `*.zip`) are gitignored. Never commit dataset archives to Git.
- **Browser Webcam**: `navigator.mediaDevices.getUserMedia` requires `localhost` or `HTTPS`. Access the dashboard via `http://localhost:5000` during local demos.

---

## 4. Roadmap / Next Steps

1. Download FER-2013 and train `models/emotix_cnn.keras` for 50 epochs (`val_accuracy` target: ~65–70%).
2. Optionally export to TensorFlow Lite / ONNX for edge deployment.
3. Integrate Spotify Web API or YouTube Music OAuth for one-click playback from `MOOD_PLAYLISTS`.
4. Add user-configurable privacy consent toggle before enabling webcam capture.
