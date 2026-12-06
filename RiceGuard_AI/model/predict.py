
"""Inference engine used by the Streamlit app.

Owner: Member 4.

Public contract:

    predict_image(image, use_mock=None) -> {
        "predicted_class": str,
        "confidence": float,
        "probabilities": {class_name: float},
        "is_low_confidence": bool,
        "is_mock": bool,
    }

The notebook and application share this preprocessing contract:
    - RGB
    - 224 x 224
    - pixel values in [0, 1]

MobileNetV2 performs its additional [-1, 1] rescaling internally.
Do not apply mobilenet_v2.preprocess_input here.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

from config import settings
from preprocessing.image_preprocessing import preprocess_pil_image


# ---------------------------------------------------------------------------
# Class names
# ---------------------------------------------------------------------------
def _get_display_class_names() -> list[str]:
    """Get friendly class names in the trained model's output order."""
    mapping = settings.load_class_mapping()

    model_class_names = [
        name
        for name, index in sorted(
            mapping.items(),
            key=lambda item: item[1]
        )
    ]

    return [
        settings.CLASS_DISPLAY_NAMES.get(
            name,
            name.replace("_", " ").title()
        )
        for name in model_class_names
    ]


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------
def _build_result(
    probs: np.ndarray,
    is_mock: bool
) -> Dict:
    """Convert model probabilities into the application's result format."""
    probs = np.asarray(probs, dtype=np.float32).reshape(-1)

    class_names = _get_display_class_names()

    if len(probs) != len(class_names):
        raise ValueError(
            f"Model returned {len(probs)} probabilities, "
            f"but {len(class_names)} classes are configured."
        )

    if not np.all(np.isfinite(probs)):
        raise ValueError("Model returned invalid probability values.")

    if np.any(probs < 0):
        raise ValueError("Model returned negative probability values.")

    total = float(np.sum(probs))

    if total <= 0:
        raise ValueError("Model returned probabilities with a zero sum.")

    # Ensure probabilities sum to 1.
    probs = probs / total

    predicted_index = int(np.argmax(probs))

    return {
        "predicted_class": class_names[predicted_index],
        "confidence": float(probs[predicted_index]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(class_names, probs)
        },
        "is_low_confidence": bool(
            probs[predicted_index] < settings.CONFIDENCE_THRESHOLD
        ),
        "is_mock": is_mock,
    }


# ---------------------------------------------------------------------------
# Mock prediction
# ---------------------------------------------------------------------------
def mock_predict(image: Image.Image) -> Dict:
    """Generate a deterministic fake prediction for UI development.

    Always returns is_mock=True. This is not a real disease diagnosis.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image.")

    seed = int(
        hashlib.md5(image.tobytes()).hexdigest()[:8],
        16
    )

    probs = np.random.default_rng(seed).dirichlet(
        np.ones(len(settings.MODEL_CLASS_NAMES))
    )

    return _build_result(
        probs,
        is_mock=True
    )


# ---------------------------------------------------------------------------
# Real model loading
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_model(model_path: str = str(settings.MODEL_PATH)):
    """Load the trained Keras model once and cache it."""
    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Trained RiceGuard model was not found:\n{path}\n\n"
            "Please run RiceGuard_training.ipynb first and export "
            "riceguard_model.keras into model/saved_models/."
        )

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for real predictions. "
            "Install the project's TensorFlow dependencies first."
        ) from exc

    try:
        model = tf.keras.models.load_model(path)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load the trained model: {path}"
        ) from exc

    # Check model output size against the class mapping.
    output_shape = model.output_shape

    if isinstance(output_shape, list):
        raise ValueError(
            "RiceGuard expects a single-output classification model."
        )

    output_classes = output_shape[-1]
    expected_classes = len(settings.load_class_mapping())

    if output_classes != expected_classes:
        raise ValueError(
            "Model output size does not match class_indices.json.\n"
            f"Model outputs: {output_classes}\n"
            f"Class mapping entries: {expected_classes}\n"
            "Please make sure the model and class_indices.json "
            "come from the same training run."
        )

    return model


# ---------------------------------------------------------------------------
# Real prediction
# ---------------------------------------------------------------------------
def real_predict(image: Image.Image) -> Dict:
    """Run the trained model on an uploaded rice leaf image."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image.")

    # Use the same shared preprocessing function as the application.
    processed_image = preprocess_pil_image(image)

    x = np.asarray(
        processed_image,
        dtype=np.float32
    )

    # Support either (224, 224, 3) or (1, 224, 224, 3).
    if x.ndim == 3:
        x = np.expand_dims(x, axis=0)

    expected_shape = (
        1,
        settings.IMG_SIZE[0],
        settings.IMG_SIZE[1],
        settings.IMAGE_CHANNELS
    )

    if x.shape != expected_shape:
        raise ValueError(
            "Preprocessed image has an unexpected shape.\n"
            f"Expected: {expected_shape}\n"
            f"Received: {x.shape}"
        )

    if not np.all(np.isfinite(x)):
        raise ValueError("Preprocessed image contains invalid values.")

    # The notebook models both expect [0, 1] inputs.
    if np.min(x) < 0 or np.max(x) > 1:
        raise ValueError(
            "Preprocessed image must contain pixel values in [0, 1]. "
            "Check PREPROCESS_MODE and preprocess_pil_image()."
        )

    model = load_model()

    predictions = model.predict(
        x,
        verbose=0
    )

    predictions = np.asarray(
        predictions,
        dtype=np.float32
    )

    if predictions.ndim != 2 or predictions.shape[0] != 1:
        raise ValueError(
            "Unexpected model prediction shape: "
            f"{predictions.shape}"
        )

    probs = predictions[0]

    # Convert logits to probabilities if the model does not return
    # a valid probability distribution.
    if (
        np.any(probs < 0)
        or not np.isclose(np.sum(probs), 1.0, atol=1e-3)
    ):
        shifted = probs - np.max(probs)
        exp_values = np.exp(shifted)
        probs = exp_values / np.sum(exp_values)

    return _build_result(
        probs,
        is_mock=False
    )


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------
def predict_image(
    image: Image.Image,
    use_mock: Optional[bool] = None
) -> Dict:
    """Single prediction entry point for the Streamlit application."""
    if use_mock is None:
        use_mock = settings.USE_MOCK_MODEL

    if use_mock:
        return mock_predict(image)

    return real_predict(image)
