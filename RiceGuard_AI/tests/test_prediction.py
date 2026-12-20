import numpy as np
import pytest
from PIL import Image

from config import settings
from model.predict import predict_image


def test_prediction_schema():
    img = Image.fromarray(
        np.zeros((224, 224, 3), dtype=np.uint8)
    )

    result = predict_image(img)

    assert set(result) == {
        "predicted_class",
        "confidence",
        "probabilities",
        "is_low_confidence",
    }

    assert result["predicted_class"] in settings.CLASS_NAMES
    assert 0 <= result["confidence"] <= 1
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6


def test_low_confidence_flag_matches_threshold():
    img = Image.fromarray(
        np.full((224, 224, 3), 128, dtype=np.uint8)
    )

    result = predict_image(img)

    expected_low = (
        result["confidence"] < settings.CONFIDENCE_THRESHOLD
    )

    assert result["is_low_confidence"] is expected_low


def test_prediction_probabilities_are_valid():
    img = Image.fromarray(
        np.arange(
            224 * 224 * 3, dtype=np.uint8
        ).reshape((224, 224, 3))
    )

    result = predict_image(img)

    probabilities = list(result["probabilities"].values())

    assert all(0 <= p <= 1 for p in probabilities)
    assert len(probabilities) == settings.NUM_CLASSES
    assert abs(sum(probabilities) - 1.0) < 1e-6
