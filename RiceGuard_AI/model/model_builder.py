"""Model architectures. Owner: Member 3. Colab/GPU only; never imported by app/.

Tier-1 tuned Custom CNN for 4-class rice leaf disease classification.

Tier-1 changes vs. prior run:
  - Removed L2 from Dense(256): over-regularising while underfitting kills learning.
  - Dropout 0.3 (was 0.5): same reason.
  - Added BatchNormalization after Dense(256) for a stable classifier head.
  - Reduced augmentation strength: Rotation 0.1, Zoom 0.1, Contrast 0.05, Brightness 0.05.
  - Learning rate 1e-3 (was 3e-4).
  - No vertical flip (unchanged).
  - No Rescaling layer: normalize() divides by 255 exactly once.

Preprocessing contract (agreed with Member 2):
  - settings.PREPROCESS_MODE == "rescale" (pixels / 255, range 0 to 1).
  - Training and inference both use to_rgb_resized() + normalize().
"""
from __future__ import annotations

from config import settings


def build_custom_cnn(num_classes):
    """Build and compile the Custom CNN.

    Parameters
    ----------
    num_classes : int
        Number of output classes (must equal len(settings.CLASS_NAMES)).

    Returns
    -------
    tf.keras.Model
        Compiled model expecting float32 input in [0, 1] with shape
        (batch, IMG_SIZE[0], IMG_SIZE[1], 3).
    """
    import tensorflow as tf  # lazy import so the Streamlit app never loads TF

    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}")

    input_shape = (settings.IMG_SIZE[0], settings.IMG_SIZE[1], 3)

    model = tf.keras.Sequential(name="riceguard_custom_cnn")

    # --- Augmentation (lighter than before; no vertical flip) ---
    model.add(tf.keras.layers.RandomFlip("horizontal", input_shape=input_shape))
    model.add(tf.keras.layers.RandomRotation(0.1))
    model.add(tf.keras.layers.RandomZoom(0.1))
    model.add(tf.keras.layers.RandomContrast(0.05))
    model.add(tf.keras.layers.RandomBrightness(0.05))

    # --- 5 conv blocks: 32, 64, 128, 256, 256 ---
    for filters in (32, 64, 128, 256, 256):
        model.add(tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Activation("relu"))
        model.add(tf.keras.layers.MaxPooling2D())

    # --- Classifier head ---
    model.add(tf.keras.layers.GlobalAveragePooling2D())
    model.add(tf.keras.layers.Dense(256, activation="relu"))   # no L2
    model.add(tf.keras.layers.BatchNormalization())            # new
    model.add(tf.keras.layers.Dropout(0.3))                    # was 0.5
    model.add(tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="probabilities",
    ))

    # --- Compile ---
    # No Rescaling layer: normalize() already scales pixels to [0, 1].
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),   # was 3e-4
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model