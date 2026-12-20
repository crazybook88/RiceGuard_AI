
import numpy as np
from PIL import Image

from config import settings
from model import predict as prediction


def install_fake_model(monkeypatch):
    """Replace the real model with a simple model for testing."""

    class FakeModel:
        def predict(self, image, verbose=0):
            num_classes = len(settings.CLASS_NAMES)

            probabilities = np.arange(
                1, num_classes + 1, dtype=np.float32
            )
            probabilities /= probabilities.sum()

            return np.array([probabilities])

    # Use the configured class names without depending on the
    # actual class_indices.json file.
    monkeypatch.setattr(
        prediction.settings,
        "load_class_mapping",
        lambda: {
            name: index
            for index, name in enumerate(settings.CLASS_NAMES)
        },
    )

    # Prevent the test from loading the actual .keras model.
    monkeypatch.setattr(
        prediction,
        "load_model",
        lambda: FakeModel(),
    )


def create_test_image():
    return Image.fromarray(
        np.zeros((224, 224, 3), dtype=np.uint8)
    )


def test_prediction_schema(monkeypatch):
    install_fake_model(monkeypatch)

    result = prediction.predict_image(create_test_image())

    assert set(result) == {
        "predicted_class",
        "confidence",
        "probabilities",
        "is_low_confidence",
    }

    assert 0 <= result["confidence"] <= 1
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6


def test_low_confidence_flag_matches_threshold(monkeypatch):
    install_fake_model(monkeypatch)

    result = prediction.predict_image(create_test_image())

    expected_low = (
        result["confidence"] < settings.CONFIDENCE_THRESHOLD
    )

    assert result["is_low_confidence"] is expected_low


def test_prediction_probabilities_are_valid(monkeypatch):
    install_fake_model(monkeypatch)

    result = prediction.predict_image(create_test_image())

    probabilities = list(result["probabilities"].values())

    assert all(0 <= p <= 1 for p in probabilities)
    assert len(probabilities) == settings.NUM_CLASSES
    assert abs(sum(probabilities) - 1.0) < 1e-6


def test_build_result_with_manual_probabilities(monkeypatch):
    install_fake_model(monkeypatch)

    num_classes = len(settings.CLASS_NAMES)

    manual_probabilities = np.arange(
        1, num_classes + 1, dtype=np.float32
    )

    result = prediction._build_result(manual_probabilities)

    assert result["confidence"] == max(
        result["probabilities"].values()
    )

    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6

    assert result["predicted_class"] == list(
        result["probabilities"].keys()
    )[-1]
