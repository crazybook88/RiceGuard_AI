"""Model architectures. Owner: Member 3. Colab/GPU only; never imported by app/."""
from __future__ import annotations

from typing import Tuple

from config import settings


def build_mobilenetv2(num_classes: int, input_shape: Tuple[int, int, int] = (*settings.IMG_SIZE, 3),
                      freeze_base: bool = True):
    """Transfer-learning model: MobileNetV2 (include_top=False) + classification head.
    Must pair with settings.PREPROCESS_MODE == 'mobilenet_v2'."""
    # TODO (Member 3): import tensorflow INSIDE the function; build + return a compiled model.
    raise NotImplementedError


def build_custom_cnn(num_classes: int, input_shape: Tuple[int, int, int] = (*settings.IMG_SIZE, 3)):
    """Small baseline CNN. Must pair with settings.PREPROCESS_MODE == 'rescale'."""
    # TODO (Member 3)
    raise NotImplementedError

"""Model architectures. Owner: Member 3. Colab/GPU only; never imported by app/.

BIG PICTURE (read this first)
-----------------------------
This file only DEFINES the neural networks. It does not load data or train anything;
train_model.py does that. Two models are defined so the team can compare them:

  1. MobileNetV2 (transfer learning): a network already trained by Google on millions
     of general photos (ImageNet). We reuse what it learned about edges, textures and
     shapes and only teach it our rice-leaf classes. Usually more accurate, trains fast.
  2. Custom CNN (baseline): a small network trained from scratch. Used as a simple
     "benchmark" to show how much transfer learning helps.
"""
from __future__ import annotations

from typing import Tuple

from config import settings


# ---------------------------------------------------------------------------
# Shared helpers (used by both models)
# ---------------------------------------------------------------------------
def _augmentation(tf):
    """Random image tweaks applied ONLY while training.

    Why: we have a limited number of leaf photos. Randomly flipping, rotating and
    zooming them shows the model "new" versions every epoch, which reduces overfitting
    (memorising the training images instead of learning real disease patterns).

    Keras switches these layers off automatically at prediction time, so Member 4's
    inference code is not affected even though they are saved inside the model.
    `tf` is passed in because we import TensorFlow lazily (inside functions only).
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),  # leaves have no "correct" orientation
            tf.keras.layers.RandomRotation(0.1),                    # rotate up to +/-10% of a full turn
            tf.keras.layers.RandomZoom(0.1),                        # zoom in/out up to 10%
        ],
        name="augmentation",
    )


def _compile(tf, model, learning_rate: float) -> None:
    """Attach the optimiser, loss and metric. A model must be compiled before fit().

    - Adam: a standard optimiser that adapts step sizes automatically.
    - learning_rate: how big each weight update is. Too big = unstable, too small = slow.
    - sparse_categorical_crossentropy: the loss for multi-class problems where labels
      are plain integers (0, 1, 2, 3). train_model.py loads labels as integers
      (label_mode="int"), so this must match. If you ever switch to one-hot labels,
      change this to "categorical_crossentropy".
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# Model 1: MobileNetV2 transfer learning
# ---------------------------------------------------------------------------
def build_mobilenetv2(num_classes: int, input_shape: Tuple[int, int, int] = (*settings.IMG_SIZE, 3),
                      freeze_base: bool = True):
    """Transfer-learning model: MobileNetV2 (include_top=False) + classification head.
    Must pair with settings.PREPROCESS_MODE == 'mobilenet_v2'.

    Pipeline inside the model:
      image -> augmentation -> MobileNetV2 backbone -> pooling -> dropout -> softmax

    Important: MobileNetV2 was pre-trained on pixel values scaled to [-1, 1]. That
    scaling is done by the shared preprocessing module BEFORE the image reaches this
    model, so we do not add a Rescaling layer here (that would double-scale).
    """
    import tensorflow as tf  # imported inside the function so app/ never loads TF by accident

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    # Input layer: a batch of 224x224 RGB images (shape comes from settings.IMG_SIZE).
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = _augmentation(tf)(inputs)

    # The pre-trained backbone.
    #   include_top=False -> drop Google's original 1000-class ImageNet output layer,
    #                        because we need our own layer for rice diseases.
    #   weights="imagenet" -> start from the pre-trained knowledge (needs internet in Colab).
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    # Frozen (trainable=False) means its weights are NOT changed during phase-1 training;
    # only our new head learns. This is fast and protects the pre-trained knowledge.
    base.trainable = not freeze_base
    # training=False keeps BatchNorm layers in "inference mode". This is the officially
    # recommended setting, even when fine-tuning, and avoids unstable accuracy.
    x = base(x, training=False)

    # The "head": turns the backbone's feature maps into class probabilities.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)  # average each feature map -> one vector per image
    x = tf.keras.layers.Dropout(0.3)(x)              # randomly drop 30% of units while training (anti-overfitting)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    # softmax -> one probability per class, summing to 1.0. This is what the Streamlit
    # app shows as the "confidence" and the probability distribution.

    model = tf.keras.Model(inputs, outputs, name="riceguard_mobilenetv2")
    # 1e-3 for the head-only phase; 1e-5 if someone builds it already unfrozen
    # (pre-trained weights need very small updates so they are not destroyed).
    _compile(tf, model, learning_rate=1e-3 if freeze_base else 1e-5)
    return model


def unfreeze_for_finetuning(model, n_layers: int = 30, learning_rate: float = 1e-5):
    """Phase 2 for MobileNetV2: unfreeze the top `n_layers` of the backbone (BatchNorm
    layers stay frozen) and recompile with a low learning rate.

    Why two phases?  Phase 1 trains only the new head (backbone frozen). Phase 2 then
    gently adjusts the last few backbone layers so they specialise in rice-leaf
    details. The earlier layers (generic edges/textures) stay frozen.
    """
    import tensorflow as tf

    # Find the backbone inside our model. We match on the name because the
    # augmentation block is also a Keras "Model" and must not be picked by mistake.
    base = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2")
    )
    base.trainable = True
    for layer in base.layers[:-n_layers]:  # everything EXCEPT the last n_layers...
        layer.trainable = False            # ...stays frozen
    for layer in base.layers:
        # BatchNorm layers keep running statistics from ImageNet; letting them update on
        # a small dataset usually hurts, so we keep them frozen.
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    # IMPORTANT: Keras only applies trainable changes after re-compiling.
    _compile(tf, model, learning_rate=learning_rate)
    return model


# ---------------------------------------------------------------------------
# Model 2: Custom CNN baseline
# ---------------------------------------------------------------------------
def build_custom_cnn(num_classes: int, input_shape: Tuple[int, int, int] = (*settings.IMG_SIZE, 3)):
    """Small baseline CNN. Must pair with settings.PREPROCESS_MODE == 'rescale'.

    'rescale' means pixels are scaled to [0, 1]. Since this network starts from random
    weights (no pre-training), it has no special expected input range.
    """
    import tensorflow as tf

    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    L = tf.keras.layers  # shorthand so the lines below stay readable
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = _augmentation(tf)(inputs)

    # Four repeating "conv blocks". Each block:
    #   Conv2D        -> scans the image with small 3x3 filters to detect patterns
    #                    (early blocks: edges/colour; later blocks: lesion shapes/textures)
    #   BatchNorm     -> keeps values well-scaled so training is faster and more stable
    #   ReLU          -> non-linearity (lets the network learn complex patterns)
    #   MaxPooling2D  -> halves width/height, keeping the strongest responses
    # The filter count grows (32 -> 64 -> 128 -> 128) as the image gets smaller:
    # fewer pixels, but richer features.
    for filters in (32, 64, 128, 128):
        x = L.Conv2D(filters, 3, padding="same", use_bias=False)(x)  # no bias: BatchNorm makes it redundant
        x = L.BatchNormalization()(x)
        x = L.Activation("relu")(x)
        x = L.MaxPooling2D()(x)

    # Classifier head
    x = L.GlobalAveragePooling2D()(x)         # collapse feature maps into one vector
    x = L.Dense(128, activation="relu")(x)    # small fully-connected layer to combine features
    x = L.Dropout(0.4)(x)                     # stronger dropout: a from-scratch model overfits more easily
    outputs = L.Dense(num_classes, activation="softmax", name="probabilities")(x)

    model = tf.keras.Model(inputs, outputs, name="riceguard_custom_cnn")
    _compile(tf, model, learning_rate=1e-3)   # from scratch, so a normal learning rate is fine
    return model
