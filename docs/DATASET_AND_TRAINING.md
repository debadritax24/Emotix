# Dataset & Training Guide

## 1. Recommended Dataset: FER-2013

Emotix is designed for the **FER-2013** (Facial Expression Recognition 2013) dataset:
- **Resolution**: `48×48` grayscale
- **Classes (7)**: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`
- **Size**: ~35,887 labeled facial images

## 2. Expected Directory Layout

Organize images into `train/` and `test/` subdirectories under `data/raw/`:

```
data/raw/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── sad/
    ├── surprise/
    └── neutral/
```

## 3. Training Command

```bash
PYTHONPATH=src python -m emotix.train \
  --train-dir data/raw/train \
  --val-dir data/raw/test \
  --output models/emotix_cnn.keras \
  --epochs 50 \
  --batch-size 64 \
  --lr 0.001
```

## 4. Training Callbacks & Artifacts

- **Best Checkpoint**: Saves the weights with highest `val_accuracy` to `models/emotix_cnn.keras`.
- **Early Stopping**: Stops if `val_loss` does not improve for 8 epochs and restores best weights.
## 5. Baseline Notebook Results (`notebooks/fer-2023.ipynb`)

From the included Kaggle training notebook ([notebooks/fer-2023.ipynb](../notebooks/fer-2023.ipynb)) on FER-2013 (`28,709` train / `7,178` test images, 75 epochs, `Adam(lr=1e-4)`):

- **Train Accuracy**: `72.20%` (`loss: 0.7858`)
- **Validation Accuracy**: `63.60%` (`loss: 0.9884`)
- **Saved Weights**: `CNN_model.h5` (can be placed in `models/CNN_model.h5` and loaded directly by `EmotionPredictor`)

### Training Accuracy & Loss Curves
![Training Curves](assets/training_curves.png)

### Validation Confusion Matrix
![Confusion Matrix](assets/confusion_matrix.png)

