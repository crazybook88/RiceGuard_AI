"""RiceGuard model architectures. Owner: Member 3.

The architectures in this module match RiceGuard_training.ipynb.
Both models accept float32 RGB images in [0, 1] with shape
(batch, IMG_SIZE[0], IMG_SIZE[1], 3).

TensorFlow is imported lazily so importing this module does not itself
initialize TensorFlow in the Streamlit application.
"""
from __future__ import annotations

from config import settings


def _validate_num_classes(num_classes: int) -> None:
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(f"num_classes must be an integer >= 2, got {num_classes!r}")


def build_custom_cnn(num_classes: int):
    """Build the notebook's Custom CNN (not compiled).

    Architecture: four convolution blocks, each with two Conv2D + BatchNorm
    + ReLU layers followed by MaxPooling2D, then GAP, Dense(128), Dropout(0.3)
    and a softmax output.
    """
    import tensorflow as tf

    _validate_num_classes(num_classes)
    input_shape = (settings.IMG_SIZE[0], settings.IMG_SIZE[1], settings.IMAGE_CHANNELS)
    layers = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = inputs

    for filters in (32, 64, 128, 256):
        for _ in range(2):
            x = layers.Conv2D(
                filters, 3, padding="same", use_bias=False
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        num_classes, activation="softmax", name="probabilities"
    )(x)

    return tf.keras.Model(inputs, outputs, name="custom_cnn")


def build_mobilenet_v2(num_classes: int):
    """Build the notebook's MobileNetV2 transfer-learning model.

    Input pixels must already be scaled to [0, 1]. The Rescaling layer inside
    this model converts them to [-1, 1], as expected by MobileNetV2. Do not
    apply MobileNetV2 preprocess_input in the data pipeline or application.
    """
    import tensorflow as tf

    _validate_num_classes(num_classes)
    input_shape = (settings.IMG_SIZE[0], settings.IMG_SIZE[1], settings.IMAGE_CHANNELS)
    layers = tf.keras.layers

    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(2.0, offset=-1.0, name="mobilenet_input_scaling")(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        num_classes, activation="softmax", name="probabilities"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenet_v2")
    return model, base