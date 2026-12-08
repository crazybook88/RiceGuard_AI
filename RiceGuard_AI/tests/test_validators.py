
import io

import pytest
from PIL import Image

from utils.validators import validate_uploaded_file, MIN_IMAGE_DIMENSION


class MockUploadedFile(io.BytesIO):
    """Simulate a Streamlit UploadedFile for testing."""

    def __init__(self, name, data):
        super().__init__(data)
        self.name = name

    def getvalue(self):
        return super().getvalue()


def create_image_file(
    name="test.jpg",
    size=(100, 100),
    image_format="JPEG",
    mode="RGB"
):
    """Create an in-memory image file for testing."""

    image = Image.new(mode, size, color=128)

    if mode == "RGBA":
        image = Image.new("RGBA", size, color=(100, 150, 200, 255))

    buffer = io.BytesIO()
    image.save(buffer, format=image_format)

    return MockUploadedFile(name, buffer.getvalue())


def test_valid_jpeg():
    uploaded_file = create_image_file()

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is True
    assert result.image is not None
    assert result.image.mode == "RGB"


def test_valid_png():
    uploaded_file = create_image_file(
        name="test.png",
        image_format="PNG"
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is True
    assert result.image is not None


def test_unsupported_extension():
    uploaded_file = create_image_file(
        name="test.gif",
        image_format="PNG"
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is False
    assert "Unsupported file type" in result.message


def test_empty_file():
    uploaded_file = MockUploadedFile("empty.jpg", b"")

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is False
    assert result.message == "The file is empty."


def test_file_exceeds_maximum_size(monkeypatch):
    uploaded_file = create_image_file()

    monkeypatch.setattr(
        "utils.validators.settings.MAX_FILE_SIZE_MB",
        0.000001
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is False
    assert "exceeds" in result.message


def test_unreadable_image():
    uploaded_file = MockUploadedFile(
        "invalid.jpg",
        b"This is not an image."
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is False
    assert "not a readable image" in result.message


def test_image_too_small():
    uploaded_file = create_image_file(
        size=(16, 16)
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is False
    assert "at least" in result.message


def test_grayscale_image_is_accepted_and_converted():
    uploaded_file = create_image_file(
        name="gray.png",
        image_format="PNG",
        mode="L"
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is True
    assert result.image.mode == "RGB"


def test_rgba_image_is_accepted_and_converted():
    uploaded_file = create_image_file(
        name="transparent.png",
        image_format="PNG",
        mode="RGBA"
    )

    result = validate_uploaded_file(uploaded_file)

    assert result.ok is True
    assert result.image.mode == "RGB"


def test_none_upload():
    result = validate_uploaded_file(None)

    assert result.ok is False
    assert result.image is None


def test_minimum_dimension_constant():
    assert MIN_IMAGE_DIMENSION == 32
