# Emotix Architecture

## 1. End-to-End Pipeline

```
[Camera / Upload]
       │
       ▼
[FacePreprocessor]  ──► Haar Cascade ROI crop ──► Grayscale + HistEq ──► 48×48×1 float32
       │
       ▼
[EmotionPredictor]
  ├─ If models/emotix_cnn.keras exists: 4-Block CNN Softmax Inference
  └─ Else (demo_fallback=True): Deterministic Luminance/Contrast Heuristic
       │
       ▼
[MoodSessionTracker]
  ├─ Maps dominant emotion ──► MOOD_PLAYLISTS (Music Recommendation)
  └─ Evaluates sliding window ──► Distress Ratio >= 0.70 ──► Wellness Check-In
```

## 2. CNN Design (`src/emotix/model.py`)

The model is a 4-block VGG-inspired Convolutional Neural Network tailored for `48×48` grayscale facial expressions:

| Stage | Layers | Output Shape | Purpose |
| :--- | :--- | :--- | :--- |
| Input | `Input(48, 48, 1)` | `(48, 48, 1)` | Normalized grayscale face ROI |
| Block 1 | `2 × Conv2D(64, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(24, 24, 64)` | Edges, brow & lip contours |
| Block 2 | `2 × Conv2D(128, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(12, 12, 128)` | Local facial textures & creases |
| Block 3 | `2 × Conv2D(256, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(6, 6, 256)` | Expression-specific muscle groups |
| Block 4 | `Conv2D(512, 3×3) + BN + MaxPool(2×2) + Dropout(0.25)` | `(3, 3, 512)` | Global facial configuration |
| Head | `Flatten → Dense(512) → Dense(256) → Dense(7, softmax)` | `(7,)` | 7-class probability distribution |

## 3. Loss & Optimization

- **Loss**: `categorical_crossentropy`
- **Optimizer**: `Adam(learning_rate=1e-3)` with `ReduceLROnPlateau(factor=0.5, patience=3)`
- **Regularization**: BatchNormalization after every convolutional/dense layer, spatial Dropout (`0.25`), dense Dropout (`0.50`), and data augmentation during training.
