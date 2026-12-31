# Emotix Architecture

## 1. End-to-End Pipeline

```
[Browser Image Upload / Webcam Frame]
       │
       ▼
[HTTP & Security Layer]  (app.py, src/emotix/security.py)
  ├─ Same-origin POST/DELETE origin guard (403 on untrusted Origin)
  ├─ Base64 / byte / PIL dimension validation (<= 10 MB, <= 4096×4096, <= 16M px)
  └─ Redis-backed rate limit (60 req/min on /api/*)
       │
       ▼
[FacePreprocessor]       (src/emotix/preprocessing.py)
  └─ Thread-locked OpenCV multi-pass Haar + CLAHE ROI detection
       │  (Fallback to full 48×48 grayscale image when no frontal/profile face found on upload)
       ▼
[EmotionPredictor]       (src/emotix/predictor.py, src/emotix/model.py)
  ├─ compile=False Keras 4-block CNN Softmax inference (cnn-inference)
  └─ Heuristic fallback allowed ONLY outside production when EMOTIX_DEMO_FALLBACK=true
       │
       ▼
[Session & Response]     (src/emotix/session.py, src/emotix/actions.py)
  ├─ Thread-safe per-session analytics (SessionAnalytics, SessionStateStore LRU)
  └─ Optional curated visible-expression playlist suggestion (MoodSessionTracker)
```

---

## 2. Backend Module Layout (`src/emotix/`)

| Module | Responsibility |
| :--- | :--- |
| `app.py` | Flask application factory, HTTP endpoints (`/`, `/api/health`, `/api/predict`, `/api/reset`, optional `/api/uploads*`), security headers, error handlers |
| `src/emotix/config.py` | Taxonomy (`EMOTION_LABELS`), display colors, `ModelConfig`, and `ActionConfig` |
| `src/emotix/security.py` | Request limits, CSP string, PIL format/dimension verification, token parsing, Redis check, filename sanitization |
| `src/emotix/session.py` | Thread-safe `SessionAnalytics` (`RLock`) and bounded LRU `SessionStateStore` (`MAX_SESSIONS=512`) |
| `src/emotix/preprocessing.py` | Thread-locked Haar Cascade + CLAHE detection, clamped ROI rescaling, `48×48×1` `[0, 1]` normalization |
| `src/emotix/model.py` | 4-block VGG-style Keras CNN builder (`build_emotion_cnn`) |
| `src/emotix/predictor.py` | Unified predictor loading verified `.keras` weights (`compile=False`) or dev-only heuristic fallback |
| `src/emotix/actions.py` | Thread-safe `MoodSessionTracker` and `MOOD_PLAYLISTS` mapping |
| `src/emotix/database.py` | Token-scoped SQLite (`dev`) and MongoDB (`prod` opt-in) upload persistence |

---

## 3. CNN Design (`src/emotix/model.py`)

The model is a 4-block Convolutional Neural Network tailored for `48×48` grayscale facial expressions:

| Stage | Layers | Output Shape | Purpose |
| :--- | :--- | :--- | :--- |
| Input | `Input(48, 48, 1)` | `(48, 48, 1)` | Normalized grayscale face ROI |
| Block 1 | `2 × Conv2D(64, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(24, 24, 64)` | Edges, brow & lip contours |
| Block 2 | `2 × Conv2D(128, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(12, 12, 128)` | Local facial textures & creases |
| Block 3 | `2 × Conv2D(256, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(6, 6, 256)` | Expression-specific muscle groups |
| Block 4 | `Conv2D(512, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(3, 3, 512)` | Global facial configuration |
| Head | `Flatten → Dense(512) → Dense(256) → Dense(7, softmax)` | `(7,)` | 7-class visible-expression distribution |

## 4. Training Optimization

- **Loss**: `categorical_crossentropy`
- **Optimizer**: `Adam` (`ReduceLROnPlateau` + `EarlyStopping` monitoring validation loss/accuracy)
- **Regularization**: `BatchNormalization` after convolutional and dense layers, spatial `Dropout(0.25)`, dense `Dropout(0.50)`, and image augmentation during training.
