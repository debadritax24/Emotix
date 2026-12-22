"""CLI training pipeline for the Emotix facial expression CNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from emotix.config import DATA_DIR, EMOTION_LABELS, MODELS_DIR, ModelConfig
from emotix.model import build_emotion_cnn


def train_model(
    train_dir: Path,
    val_dir: Path,
    output_path: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    """Train the Emotix CNN on directory-structured FER-2013 images."""
    from tensorflow.keras import callbacks
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    cfg = ModelConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        default_model_path=output_path,
    )

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        shear_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    classes = [label.lower() for label in EMOTION_LABELS]
    train_gen = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=cfg.image_size,
        color_mode="grayscale",
        classes=classes,
        batch_size=cfg.batch_size,
        class_mode="categorical",
        shuffle=True,
    )
    val_gen = val_datagen.flow_from_directory(
        directory=str(val_dir),
        target_size=cfg.image_size,
        color_mode="grayscale",
        classes=classes,
        batch_size=cfg.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = build_emotion_cnn(cfg)

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=cfg.epochs,
        callbacks=cb_list,
    )

    metrics_path = output_path.with_suffix(".metrics.json")
    metrics_payload = {
        "epochs_completed": len(history.history.get("loss", [])),
        "best_val_accuracy": max(history.history.get("val_accuracy", [0.0])),
        "final_val_loss": history.history.get("val_loss", [0.0])[-1],
        "labels": list(EMOTION_LABELS),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved trained model to {output_path}")
    print(f"Saved training summary to {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Emotix facial emotion CNN.")
    parser.add_argument("--train-dir", type=Path, default=DATA_DIR / "raw" / "train")
    parser.add_argument("--val-dir", type=Path, default=DATA_DIR / "raw" / "test")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "emotix_cnn.keras")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_model(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()
