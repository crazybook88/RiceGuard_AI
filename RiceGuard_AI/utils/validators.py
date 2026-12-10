
"""Upload validation for Streamlit UploadedFile objects. Owner: Member 5."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError

from config import settings


# Minimum accepted width and height, in pixels.
# Very small images may not contain enough visual information for detection.
MIN_IMAGE_DIMENSION = 32


@dataclass
class ValidationResult:
    """Result returned by validate_uploaded_file()."""

    ok: bool
    message: str = ""
    image: Optional[Image.Image] = None


def validate_uploaded_file(uploaded_file) -> ValidationResult:
    """
    Validate an uploaded image.

    Checks:
    1. Supported file extension.
    2. File is not empty.
    3. File size does not exceed the configured limit.
    4. File can be opened and decoded by Pillow.
    5. Image dimensions are at least 32 x 32 pixels.

    Accepted image modes:
    RGB, RGBA, grayscale (L), palette (P), and other
    Pillow-readable modes that can be converted to RGB.

    Returns:
        ValidationResult(ok, message, image)
    """

    if uploaded_file is None:
        return ValidationResult(False, "Please upload an image.")

    filename = getattr(uploaded_file, "name", "")

    if not filename:
        return ValidationResult(False, "Invalid uploaded file.")

    # 1. Check file extension
    ext = Path(filename).suffix.lower()

    if ext not in settings.ALLOWED_EXTENSIONS:
        return ValidationResult(
            False,
            f"Unsupported file type '{ext}'. Please upload JPG, JPEG or PNG."
        )

    # 2. Read file data
    try:
        if hasattr(uploaded_file, "getvalue"):
            data = uploaded_file.getvalue()
        else:
            uploaded_file.seek(0)
            data = uploaded_file.read()
            uploaded_file.seek(0)
    except (OSError, ValueError):
        return ValidationResult(False, "Unable to read the uploaded file.")

    # 3. Check empty file
    if not data:
        return ValidationResult(False, "The file is empty.")

    # 4. Check file size
    max_size = settings.MAX_FILE_SIZE_MB * 1024 * 1024

    if len(data) > max_size:
        return ValidationResult(
            False,
            f"File exceeds {settings.MAX_FILE_SIZE_MB} MB."
        )

    # 5. Check whether Pillow can read the image
    try:
        with Image.open(BytesIO(data)) as test_image:
            test_image.verify()

        with Image.open(BytesIO(data)) as opened_image:
            opened_image.load()

            # Apply EXIF orientation before checking dimensions.
            oriented_image = ImageOps.exif_transpose(opened_image)

            width, height = oriented_image.size

            # 6. Check minimum image dimensions
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                return ValidationResult(
                    False,
                    f"Image must be at least {MIN_IMAGE_DIMENSION} x "
                    f"{MIN_IMAGE_DIMENSION} pixels."
                )

            # Convert accepted image modes into RGB.
            # This ensures consistent input for image preprocessing.
            rgb_image = oriented_image.convert("RGB").copy()

        return ValidationResult(
            True,
            "Image uploaded successfully.",
            rgb_image
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):
        return ValidationResult(
            False,
            "The file is not a readable image."
        )
