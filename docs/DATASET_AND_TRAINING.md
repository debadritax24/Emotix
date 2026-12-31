# Dataset & Training Guide

## 1. Dataset: FER-2013

Emotix is designed for the **FER-2013** (Facial Expression Recognition 2013) dataset:
- **Resolution**: `48×48` grayscale
- **Classes (7)**: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`
- **Size**: ~35,887 labeled facial images

## 2. Directory Layout & Validation Split

Organize the raw Kaggle folders under `data/raw/train/` and `data/raw/test/`, then create a clean 10% validation split with [scripts/prepare_split.py](../scripts/prepare_split.py) so `test/` remains strictly held out:

```bash
python scripts/prepare_split.py
```

Resulting layout:

```
data/raw/
├── train/<emotion>/
├── val/<emotion>/
└── test/<emotion>/
```

## 3. Training Command

```bash
PYTHONPATH=src python -m emotix.train \
  --train-dir data/raw/train \
  --val-dir data/raw/val \
  --output models/emotix_cnn.keras \
  --epochs 50 \
  --batch-size 32 \
  --lr 0.00054
```

To resume from an existing checkpoint (`--epochs` must exceed `epochs_completed` in `.metrics.json`):

```bash
PYTHONPATH=src python -m emotix.train --resume --epochs 60
```

## 4. Training Callbacks & Artifacts

- **Best Checkpoint**: Saves weights with the highest `val_accuracy` to `models/emotix_cnn.keras` and records evaluation metrics in `models/emotix_cnn.metrics.json`.
- **Early Stopping & LR Decay**: Stops if `val_loss` stalls for 8 epochs and halves learning rate after 3 epochs on a plateau (`ReduceLROnPlateau`).

## 5. Baseline Notebook Results (`notebooks/fer-2023.ipynb`)

From the exploratory Kaggle training notebook ([notebooks/fer-2023.ipynb](../notebooks/fer-2023.ipynb)) on FER-2013 (`28,709` train / `7,178` test images, 75 epochs, `Adam(lr=1e-4)`):

- **Train Accuracy**: `72.20%` (`loss: 0.7858`)
- **Validation Accuracy**: `63.60%` (`loss: 0.9884`)

### Training Accuracy & Loss Curves
![Training Curves](assets/training_curves.png)

### Validation Confusion Matrix
![Confusion Matrix](assets/confusion_matrix.png)
