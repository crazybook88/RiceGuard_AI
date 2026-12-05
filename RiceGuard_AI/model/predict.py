"""Inference engine used by the Streamlit app. Owner: Member 4.

Public contract (do NOT change without telling the whole team):

    predict_image(image, use_mock=None) -> {
        "predicted_class": str,
        "confidence": float,                  # 0-1
        "probabilities": {class_name: float}, # sums to ~1
        "is_low_confidence": bool,
        "is_mock": bool,
    }
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

from config import settings
from preprocessing.image_preprocessing import preprocess_pil_image


def _build_result(probs: np.ndarray, is_mock: bool) -> Dict:
    names = settings.CLASS_NAMES
    idx = int(np.argmax(probs))
    return {
        "predicted_class": names[idx],
        "confidence": float(probs[idx]),
        "probabilities": {n: float(p) for n, p in zip(names, probs)},
        "is_low_confidence": bool(probs[idx] < settings.CONFIDENCE_THRESHOLD),
        "is_mock": is_mock,
    }


def mock_predict(image: Image.Image) -> Dict:
    """Deterministic FAKE prediction so UI work can start before training.
    Always flagged is_mock=True so the UI can show a 'demo only' banner."""
    seed = int(hashlib.md5(image.tobytes()).hexdigest()[:8], 16)
    probs = np.random.default_rng(seed).dirichlet(np.ones(len(settings.CLASS_NAMES)))
    return _build_result(probs, is_mock=True)


@lru_cache(maxsize=1)
def load_model(model_path: str = str(settings.MODEL_PATH)):
    """Load the .keras model once (cached)."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. "
            "Download 'riceguard_model.keras' from Google Drive and place it in 'model/saved_models/'."
        )

    import tensorflow as tf

    return tf.keras.models.load_model(str(path))


def _align_probs_with_class_indices(probs: np.ndarray) -> np.ndarray:
    """Align model output probabilities to settings.CLASS_NAMES order if class_indices.json exists."""
    indices_path = Path(
        getattr(
            settings,
            "CLASS_INDICES_PATH",
            Path(settings.MODEL_PATH).parent / "class_indices.json",
        )
    )
    if not indices_path.exists():
        return probs

    with indices_path.open("r", encoding="utf-8") as f:
        class_to_idx: Dict[str, int] = json.load(f)

    aligned = np.zeros(len(settings.CLASS_NAMES), dtype=np.float64)
    for i, class_name in enumerate(settings.CLASS_NAMES):
        if class_name not in class_to_idx:
            return probs
        aligned[i] = probs[int(class_to_idx[class_name])]
    return aligned


def real_predict(image: Image.Image) -> Dict:
    """Run the real model."""
    x = preprocess_pil_image(image)
    probs = np.asarray(load_model().predict(x)[0], dtype=np.float64)

    # Ensure probabilities are valid and sum to ~1 (handles unnormalized logits if any)
    if not np.isclose(np.sum(probs), 1.0, atol=1e-3) or np.any(probs < 0):
        exp_probs = np.exp(probs - np.max(probs))
        probs = exp_probs / np.sum(exp_probs)

    probs = _align_probs_with_class_indices(probs)
    return _build_result(probs, is_mock=False)


def predict_image(image: Image.Image, use_mock: Optional[bool] = None) -> Dict:
    """Single entry point for the UI."""
    use_mock = settings.USE_MOCK_MODEL if use_mock is None else use_mock
    return mock_predict(image) if use_mock else real_predict(image)