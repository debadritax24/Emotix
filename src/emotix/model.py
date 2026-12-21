"""CNN architecture definition for Emotix facial expression recognition."""

from __future__ import annotations

from typing import TYPE_CHECKING

from emotix.config import ModelConfig

if TYPE_CHECKING:
    import tensorflow as tf


def build_emotion_cnn(config: ModelConfig | None = None) -> "tf.keras.Model":
    """Build and compile a 4-block CNN for 48x48 grayscale facial emotion classification.

    Architecture:
        - 4 convolutional feature-extraction blocks (64 -> 128 -> 256 -> 512 filters)
          each using Conv2D (same padding, ReLU), BatchNormalization, MaxPooling2D,
          and spatial Dropout to extract physiological facial landmarks (brows, eyes,
          nasolabial folds, mouth curvature) without overfitting.
        - Dense classifier head (512 -> 256 -> num_classes softmax).
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers

    cfg = config or ModelConfig()
    input_shape = (*cfg.image_size, cfg.channels)

    model = models.Sequential(
        [
            layers.Input(shape=input_shape, name="face_grayscale_input"),
            # Block 1: Low-level edges and contours
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(cfg.dropout_rate),
            # Block 2: Local facial textures (brows, eyelids, corners of mouth)
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(cfg.dropout_rate),
            # Block 3: Mid-level expression components
            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(cfg.dropout_rate),
            # Block 4: High-level emotional configuration
            layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(cfg.dropout_rate),
            # Classification head
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(cfg.dense_dropout_rate),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(cfg.dense_dropout_rate),
            layers.Dense(cfg.num_classes, activation="softmax", name="emotion_probs"),
        ],
        name="emotix_cnn",
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
