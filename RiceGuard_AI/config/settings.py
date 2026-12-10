
"""Central configuration. EVERY constant shared between modules lives here.

Rule: no other file may hardcode class names, image size, split ratios,
thresholds or paths. Import them from this module instead.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------- paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATASET_DIR: Path = BASE_DIR / "dataset"
RAW_DIR: Path = DATASET_DIR / "raw"
CLEANED_DIR: Path = DATASET_DIR / "cleaned"
TRAIN_DIR: Path = DATASET_DIR / "train"
VAL_DIR: Path = DATASET_DIR / "validation"
TEST_DIR: Path = DATASET_DIR / "test"

SAVED_MODELS_DIR: Path = BASE_DIR / "model" / "saved_models"
MODEL_PATH: Path = SAVED_MODELS_DIR / "riceguard_model.keras"
CLASS_INDICES_PATH: Path = SAVED_MODELS_DIR / "class_indices.json"

DATA_DIR: Path = BASE_DIR / "data"
HISTORY_CSV: Path = DATA_DIR / "detection_history.csv"

# ---------------------------------------------------------------- images
IMG_SIZE: Tuple[int, int] = (224, 224)
IMAGE_CHANNELS: int = 3

ALLOWED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
MAX_FILE_SIZE_MB: float = 10.0

# Notebook models both receive RGB images in the [0, 1] range.
#
# Custom CNN: receives [0, 1] directly.
# MobileNetV2: its model contains an internal Rescaling layer
# that converts [0, 1] to [-1, 1].
#
# Do not apply MobileNetV2 preprocess_input again in the app.
PREPROCESS_MODE: str = "rescale"

# ---------------------------------------------------------------- classes
# These are the actual folder/model class names used by the notebook.
# Their order must match the model output indices.
DEFAULT_MODEL_CLASS_NAMES: List[str] = [
    "Healthy",
    "bacterial_leaf_blight",
    "brown_spot",
    "leaf_blast",
]

# User-friendly names displayed in the application.
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "Healthy": "Healthy Rice Leaf",
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "brown_spot": "Brown Spot",
    "leaf_blast": "Rice Blast",
}


def load_class_mapping() -> Dict[str, int]:
    """Load {class_name: model_output_index} from the trained model folder."""
    if not CLASS_INDICES_PATH.exists():
        return {
            name: index
            for index, name in enumerate(DEFAULT_MODEL_CLASS_NAMES)
        }

    try:
        mapping = json.loads(
            CLASS_INDICES_PATH.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(
            f"Unable to read class mapping: {CLASS_INDICES_PATH}"
        ) from exc

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("class_indices.json must contain a non-empty dictionary.")

    if not all(
        isinstance(name, str) and isinstance(index, int)
        for name, index in mapping.items()
    ):
        raise ValueError(
            "class_indices.json must use class names as keys "
            "and integer indices as values."
        )

    indices = sorted(mapping.values())

    if indices != list(range(len(mapping))):
        raise ValueError(
            "Class indices must be continuous and start from zero."
        )

    return mapping


# Actual model/dataset class names in model-output order.
CLASS_MAPPING: Dict[str, int] = load_class_mapping()

MODEL_CLASS_NAMES: List[str] = [
    name
    for name, index in sorted(
        CLASS_MAPPING.items(),
        key=lambda item: item[1]
    )
]

# Friendly labels in exactly the same model-output order.
CLASS_NAMES: List[str] = [
    CLASS_DISPLAY_NAMES.get(name, name.replace("_", " ").title())
    for name in MODEL_CLASS_NAMES
]

NUM_CLASSES: int = len(MODEL_CLASS_NAMES)

# ---------------------------------------------------------------- data split
SPLIT_RATIOS: Dict[str, float] = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

RANDOM_SEED: int = 42
PHASH_HAMMING_THRESHOLD: int = 5   # Used to detect similar images for review, not automatic deletion.
N_SPLITS: int = 20

# ---------------------------------------------------------------- training
BATCH_SIZE: int = 32
EPOCHS: int = 50

# ---------------------------------------------------------------- inference
CONFIDENCE_THRESHOLD: float = 0.60

# Keep True while the real model has not been trained/exported.
# Change to False when riceguard_model.keras is available.
USE_MOCK_MODEL: bool = False 
