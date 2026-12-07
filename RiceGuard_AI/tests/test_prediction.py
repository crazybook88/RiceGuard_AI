import numpy as np
from PIL import Image

from config import settings
from model.predict import predict_image


def test_mock_schema():
    img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    r = predict_image(img, use_mock=True)
    assert set(r) == {"predicted_class", "confidence", "probabilities", "is_low_confidence", "is_mock"}
    assert r["is_mock"] is True
    assert r["predicted_class"] in settings.CLASS_NAMES
    assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-6


def test_low_confidence_flag_matches_threshold():
    img = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
    r = predict_image(img, use_mock=True)
    expected_low = r["confidence"] < settings.CONFIDENCE_THRESHOLD
    assert r["is_low_confidence"] is expected_low


def test_mock_determinism():
    arr = np.arange(32 * 32 * 3, dtype=np.uint8).reshape((32, 32, 3))
    img1 = Image.fromarray(arr.copy())
    img2 = Image.fromarray(arr.copy())

    r1 = predict_image(img1, use_mock=True)
    r2 = predict_image(img2, use_mock=True)

    assert r1 == r2