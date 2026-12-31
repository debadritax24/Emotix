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
    resume: bool = False,
    initial_epoch: int | None = None,
) -> None:
    """Train or resume training the Emotix CNN on directory-structured FER-2013 images."""
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    import tensorflow as tf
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
    metrics_path = output_path.with_suffix(".metrics.json")

    start_epoch = initial_epoch or 0
    prev_best_val_acc: float | None = None
    if resume and output_path.exists():
        model = tf.keras.models.load_model(output_path)
        if metrics_path.exists():
            try:
                prev = json.loads(metrics_path.read_text(encoding="utf-8"))
                if initial_epoch is None:
                    start_epoch = int(prev.get("epochs_completed", 0))
                if "best_val_accuracy" in prev:
                    prev_best_val_acc = float(prev["best_val_accuracy"])
            except Exception:
                pass
        if start_epoch >= cfg.epochs:
            raise ValueError(
                f"Target --epochs ({cfg.epochs}) must exceed resume start_epoch ({start_epoch})."
            )
        print(
            f"Resuming from {output_path} at epoch {start_epoch} "
            f"(previous best val_accuracy={prev_best_val_acc})"
        )
    else:
        model = build_emotion_cnn(cfg)

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_accuracy",
            save_best_only=True,
            initial_value_threshold=prev_best_val_acc,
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
        initial_epoch=start_epoch,
        callbacks=cb_list,
    )

    # Evaluate the best saved checkpoint on validation (and held-out test if present)
    best_model = tf.keras.models.load_model(output_path) if output_path.exists() else model
    val_loss, val_acc = best_model.evaluate(val_gen, verbose=0)
    run_val_accs = history.history.get("val_accuracy", [])
    best_val_acc = max([val_acc, *(run_val_accs or [0.0]), *( [prev_best_val_acc] if prev_best_val_acc is not None else [] )])

    metrics_payload: dict[str, object] = {
        "epochs_completed": start_epoch + len(history.history.get("loss", [])),
        "best_val_accuracy": round(float(best_val_acc), 4),
        "final_val_loss": round(float(val_loss), 4),
        "labels": list(EMOTION_LABELS),
    }

    test_dir = val_dir.parent / "test"
    if test_dir.is_dir():
        test_gen = val_datagen.flow_from_directory(
            directory=str(test_dir),
            target_size=cfg.image_size,
            color_mode="grayscale",
            classes=classes,
            batch_size=cfg.batch_size,
            class_mode="categorical",
            shuffle=False,
        )
        test_loss, test_acc = best_model.evaluate(test_gen, verbose=0)
        metrics_payload["test_accuracy"] = round(float(test_acc), 4)
        metrics_payload["test_loss"] = round(float(test_loss), 4)

    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved trained model to {output_path}")
    print(f"Saved training summary to {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Emotix facial emotion CNN.")
    parser.add_argument("--train-dir", type=Path, default=DATA_DIR / "raw" / "train")
    parser.add_argument("--val-dir", type=Path, default=DATA_DIR / "raw" / "val")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "emotix_cnn.keras")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint.")
    parser.add_argument("--initial-epoch", type=int, default=None)
    args = parser.parse_args()

    train_model(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume=args.resume,
        initial_epoch=args.initial_epoch,
    )


if __name__ == "__main__":
    main()
