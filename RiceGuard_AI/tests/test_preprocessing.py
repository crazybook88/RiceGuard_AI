import numpy as np
import pytest
from PIL import Image

from preprocessing.image_preprocessing import normalize, preprocess_pil_image, to_rgb_resized


@pytest.mark.parametrize("mode,lo,hi", [("mobilenet_v2", -1.0, 1.0), ("rescale", 0.0, 1.0)])
def test_shape_and_range(mode, lo, hi):
    img = Image.fromarray(np.random.randint(0, 256, (50, 80, 4), dtype=np.uint8), "RGBA")
    out = preprocess_pil_image(img, mode)
    assert out.shape == (1, 224, 224, 3)
    assert out.dtype == np.float32
    assert out.min() >= lo - 1e-6 and out.max() <= hi + 1e-6


@pytest.mark.parametrize("pil_mode", ["L", "P"])
@pytest.mark.parametrize("norm_mode,lo,hi", [("mobilenet_v2", -1.0, 1.0), ("rescale", 0.0, 1.0)])
def test_grayscale_and_palette_images(pil_mode, norm_mode, lo, hi):
    gray = Image.fromarray(np.random.randint(0, 256, (64, 64), dtype=np.uint8), "L")
    img = gray.convert("P") if pil_mode == "P" else gray
    out = preprocess_pil_image(img, norm_mode)
    assert out.shape == (1, 224, 224, 3)
    assert out.dtype == np.float32
    assert out.min() >= lo - 1e-6 and out.max() <= hi + 1e-6


@pytest.mark.parametrize("mode", ["mobilenet_v2", "rescale"])
def test_train_vs_inference_parity(mode):
    rgb_arr = np.random.randint(0, 256, (100, 120, 3), dtype=np.uint8)
    pil_img = Image.fromarray(rgb_arr, "RGB")

    # Inference single-image helper
    inf_out = preprocess_pil_image(pil_img, mode)

    # Training batch pipeline using shared primitives (to_rgb_resized + normalize)
    resized_rgb = to_rgb_resized(pil_img)
    train_batch = normalize(np.expand_dims(np.asarray(resized_rgb, dtype=np.float32), axis=0), mode)

    np.testing.assert_allclose(inf_out, train_batch, rtol=1e-6, atol=1e-6)