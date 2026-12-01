"""Model architectures. Owner: Member 3. Colab/GPU only; never imported by app/.

This file only DEFINES the Custom CNN. It does not load data or train anything.
train_model.py does that.

No Rescaling / preprocess_input layer is used here, because Member 2's shared
normalize() already divides pixels by 255 (range 0 to 1). Adding a Rescaling
layer would divide by 255 twice.
"""
from __future__ import annotations

from config import settings


def build_custom_cnn(num_classes):
    """Small Custom CNN trained from scratch.

    Must pair with settings.PREPROCESS_MODE == 'rescale'
    (pixels already scaled to [0, 1] by Member 2's preprocessing module).
    """
    import tensorflow as tf  # imported here so the Streamlit app never loads TF

    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}")

    input_shape = (settings.IMG_SIZE[0], settings.IMG_SIZE[1], 3)

    model = tf.keras.Sequential(name="riceguard_custom_cnn")

    # --- Data augmentation (only active while training) ---
    model.add(tf.keras.layers.RandomFlip("horizontal_and_vertical",
                                         input_shape=input_shape))
    model.add(tf.keras.layers.RandomRotation(0.1))
    model.add(tf.keras.layers.RandomZoom(0.1))

    # --- Block 1 ---
    model.add(tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D())

    # --- Block 2 ---
    model.add(tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D())

    # --- Block 3 ---
    model.add(tf.keras.layers.Conv2D(128, 3, padding="same", use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D())

    # --- Block 4 ---
    model.add(tf.keras.layers.Conv2D(128, 3, padding="same", use_bias=False))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D())

    # --- Classifier head ---
    model.add(tf.keras.layers.GlobalAveragePooling2D())
    model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dropout(0.4))
    model.add(tf.keras.layers.Dense(num_classes,
                                    activation="softmax",
                                    name="probabilities"))

    # --- Compile ---
    # No Rescaling layer: normalize() already scales pixels to [0, 1].
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model