"""Train and compare RiceGuard Custom CNN and MobileNetV2 models.

Owner: Member 3. Intended to run in Google Colab with a GPU.

RiceGuard_training.ipynb is the source of truth. Class order, display names,
image size, batch size, seed, image loading, the tf.data pipeline, the
training schedules and the exported files all follow the notebook. Where
config/settings.py disagrees with the notebook, training stops with a
message listing the differences instead of silently training something else.

Supported input layouts (under settings.DATASET_DIR, or --dataset-dir):
1. Notebook layout: Train.zip, Validation.zip and split_manifest.csv. Test.zip is
   deliberately not extracted or accessed by this script.
2. Extracted layout: train/<class_name>/... and validation/<class_name>/... .

Shared preprocessing is always performed through
preprocessing.image_preprocessing.to_rgb_resized() and normalize().
Both architectures receive float32 images in [0, 1]. MobileNetV2 performs
its own internal [0, 1] -> [-1, 1] conversion.

Outputs in model/saved_models/:
- custom_cnn.keras
- mobilenet_v2.keras
- riceguard_model.keras (winner by validation macro F1)
- class_indices.json ({friendly_class_name: output_index})
- validation_comparison.csv
- *_history.json

The test split is not used in training, model selection, or this script.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from config import settings
from preprocessing.image_preprocessing import normalize, to_rgb_resized


NOTEBOOK_SPLITS = ("Train", "Validation")

# Constants copied from RiceGuard_training.ipynb (cells 1, 5 and 7).
NOTEBOOK_SEED = 42
NOTEBOOK_IMG_SIZE = (224, 224)
NOTEBOOK_BATCH = 32
NOTEBOOK_CLASSES = ["Healthy", "bacterial_leaf_blight", "brown_spot", "leaf_blast"]
NOTEBOOK_APP_NAMES = ["Healthy Rice Leaf", "Bacterial Leaf Blight", "Brown Spot", "Rice Blast"]
# The zip/manifest counts only line up with this exact set (notebook cell 5),
# so it is fixed here rather than taken from settings.ALLOWED_EXTENSIONS.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _check_settings_match_notebook() -> None:
    """Fail fast if config/settings.py disagrees with the notebook."""
    problems: list[str] = []
    if tuple(settings.IMG_SIZE) != NOTEBOOK_IMG_SIZE:
        problems.append(f"IMG_SIZE is {tuple(settings.IMG_SIZE)}, notebook uses {NOTEBOOK_IMG_SIZE}")
    if settings.IMAGE_CHANNELS != 3:
        problems.append(f"IMAGE_CHANNELS is {settings.IMAGE_CHANNELS}, notebook uses 3")
    if settings.BATCH_SIZE != NOTEBOOK_BATCH:
        problems.append(f"BATCH_SIZE is {settings.BATCH_SIZE}, notebook uses {NOTEBOOK_BATCH}")
    if settings.RANDOM_SEED != NOTEBOOK_SEED:
        problems.append(f"RANDOM_SEED is {settings.RANDOM_SEED}, notebook uses {NOTEBOOK_SEED}")
    if settings.PREPROCESS_MODE != "rescale":
        problems.append(
            f"PREPROCESS_MODE is {settings.PREPROCESS_MODE!r}; both notebook models need 'rescale'"
        )
    # Not settings.MODEL_CLASS_NAMES: settings derives that from class_indices.json
    # once a model has been exported, and the notebook exports display names there.
    default_classes = list(settings.DEFAULT_MODEL_CLASS_NAMES)
    if default_classes != NOTEBOOK_CLASSES:
        problems.append(
            f"DEFAULT_MODEL_CLASS_NAMES is {default_classes}; the notebook's label "
            f"order is {NOTEBOOK_CLASSES} (order matters: it defines the output indices)"
        )
    if problems:
        raise ValueError(
            "config/settings.py disagrees with RiceGuard_training.ipynb "
            "(the source of truth):\n  - " + "\n  - ".join(problems)
        )

    configured = getattr(settings, "CLASS_DISPLAY_NAMES", {}) or {}
    mismatched = {
        name: configured[name]
        for name, app_name in zip(NOTEBOOK_CLASSES, NOTEBOOK_APP_NAMES)
        if name in configured and configured[name] != app_name
    }
    if mismatched:
        print(
            "WARNING: settings.CLASS_DISPLAY_NAMES differs from the notebook's APP_NAMES: "
            f"{mismatched}. class_indices.json will use the notebook's names."
        )


def _key(value: object) -> str:
    """Normalize class-folder names the same way as the Colab notebook."""
    return "".join(character for character in str(value).lower() if character.isalnum())


def _find_case_insensitive(directory: Path, filename: str) -> Path:
    matches = [path for path in directory.iterdir() if path.name.lower() == filename.lower()]
    if not matches:
        raise FileNotFoundError(f"{filename} was not found in {directory}")
    return matches[0]


def _extract_notebook_archives(dataset_dir: Path) -> tuple[Path, Path, Path]:
    """Extract only Train.zip and Validation.zip and locate the manifest."""
    manifest_path = _find_case_insensitive(dataset_dir, "split_manifest.csv")
    extraction_root = Path(settings.DATA_DIR) / "member3_extracted"
    extraction_root.mkdir(parents=True, exist_ok=True)

    split_dirs: dict[str, Path] = {}
    for split in NOTEBOOK_SPLITS:
        target = extraction_root / split
        marker = target / ".done"
        archive = _find_case_insensitive(dataset_dir, f"{split}.zip")

        if not marker.exists():
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(target)
            marker.touch()
        split_dirs[split] = target

    return split_dirs["Train"], split_dirs["Validation"], manifest_path


def _load_original_image(path: Path) -> np.ndarray:
    """Use the shared PIL preprocessing on the original, unresized image."""
    with Image.open(path) as image:
        resized = to_rgb_resized(image, settings.IMG_SIZE)
        return np.asarray(resized, dtype=np.uint8)


def _notebook_load_image(path: Path) -> np.ndarray:
    """Notebook cell 7 load_image(), used only to check the shared preprocessing."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
            im.mode == "P" and "transparency" in im.info
        ):
            rgba = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        return np.asarray(
            im.convert("RGB").resize(NOTEBOOK_IMG_SIZE, Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )


def _check_preprocessing_parity(sample_paths: list[Path]) -> None:
    """Warn if the shared preprocessing differs from what the notebook trained on.

    The notebook and the app are meant to share the same maths. If
    preprocessing/image_preprocessing.py drifts (resampling filter, EXIF
    rotation, transparency handling, scaling), the model sees different pixels
    in training than in the app.
    """
    worst = 0
    for path in sample_paths[:16]:
        shared = _load_original_image(path).astype(np.int16)
        reference = _notebook_load_image(path).astype(np.int16)
        worst = max(worst, int(np.abs(shared - reference).max()))

    sample = np.stack([_notebook_load_image(path) for path in sample_paths[:4]])
    scaled = np.asarray(normalize(sample, mode="rescale"))
    scale_ok = scaled.dtype == np.float32 and np.allclose(
        scaled, sample.astype(np.float32) / 255.0, atol=1e-6
    )

    if worst or not scale_ok:
        print(
            "WARNING: shared preprocessing differs from the notebook "
            f"(max pixel difference {worst}/255; normalize() matches /255: {scale_ok}). "
            "Align preprocessing/image_preprocessing.py with notebook cell 7, "
            "or the trained model will see different pixels in the app."
        )
    else:
        print("Preprocessing parity with the notebook: OK")


def _load_manifest_splits(
    train_root: Path,
    val_root: Path,
    manifest_path: Path,
    class_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the notebook's zip + split_manifest.csv dataset layout."""
    import pandas as pd

    manifest = pd.read_csv(manifest_path)
    required_columns = {"split", "class", "filename"}
    missing = required_columns.difference(manifest.columns)
    if missing:
        raise ValueError(f"split_manifest.csv is missing columns: {sorted(missing)}")

    class_to_index = {name: index for index, name in enumerate(class_names)}
    manifest_classes = set(manifest["class"].astype(str))
    if manifest_classes != set(class_names):
        raise ValueError(
            "Manifest class names do not match the notebook's CLASSES. "
            f"Expected {sorted(class_names)}, found {sorted(manifest_classes)}"
        )

    def build_index(root: Path) -> dict[tuple[str, str], Path]:
        return {
            (_key(path.parent.name), path.name): path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and "__MACOSX" not in path.parts
        }

    split_info = {
        "Train": (train_root, build_index(train_root)),
        "Validation": (val_root, build_index(val_root)),
    }
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for split, (_, path_index) in split_info.items():
        rows = manifest[manifest["split"].astype(str) == split]
        if rows.empty:
            raise ValueError(f"No rows for {split!r} in {manifest_path}")
        if len(path_index) != len(rows):
            raise ValueError(
                f"{split}: found {len(path_index)} images in extracted archive, "
                f"but {len(rows)} rows in manifest"
            )

        image_paths: list[Path] = []
        labels: list[int] = []
        for _, row in rows.iterrows():
            class_name = str(row["class"])
            filename = str(row["filename"])
            image_path = path_index.get((_key(class_name), filename))
            if image_path is None:
                raise FileNotFoundError(
                    f"Cannot match {split} manifest entry: {class_name}/{filename}"
                )
            image_paths.append(image_path)
            labels.append(class_to_index[class_name])

        if split == "Train":
            _check_preprocessing_parity(image_paths)

        with ThreadPoolExecutor(max_workers=8) as pool:
            images = np.stack(list(pool.map(_load_original_image, image_paths)))
        loaded[split] = (images, np.asarray(labels, dtype=np.int64))

    # Notebook cell 5 leakage check: no group_id may appear in more than one
    # split. Only the manifest's group_id column is read, so no Test image
    # is opened.
    if "group_id" in manifest.columns:
        leaked = int((manifest.groupby("group_id")["split"].nunique() > 1).sum())
        if leaked:
            raise ValueError(
                f"Dataset leakage detected: {leaked} group_id values appear in "
                "more than one split."
            )

    x_train, y_train = loaded["Train"]
    x_val, y_val = loaded["Validation"]
    return x_train, y_train, x_val, y_val


def _check_class_folders(directory: Path, class_names: list[str]) -> None:
    found = sorted(path.name for path in directory.iterdir() if path.is_dir())
    expected = sorted(class_names)
    if found != expected:
        raise ValueError(
            f"Class folders in {directory} do not match the notebook's class names.\n"
            f"Expected: {expected}\nFound: {found}"
        )


def _load_folder_splits(
    train_dir: Path,
    val_dir: Path,
    class_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load extracted train/<class> and validation/<class> directories."""
    for directory in (train_dir, val_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {directory}")
        _check_class_folders(directory, class_names)

    def load_one(directory: Path) -> tuple[np.ndarray, np.ndarray]:
        paths: list[Path] = []
        labels: list[int] = []
        for index, class_name in enumerate(class_names):
            class_paths = sorted(
                path for path in (directory / class_name).rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            paths.extend(class_paths)
            labels.extend([index] * len(class_paths))
        if not paths:
            raise RuntimeError(f"No supported images found in {directory}")
        if directory == train_dir:
            _check_preprocessing_parity(paths)
        with ThreadPoolExecutor(max_workers=8) as pool:
            images = np.stack(list(pool.map(_load_original_image, paths)))
        return images, np.asarray(labels, dtype=np.int64)

    x_train, y_train = load_one(train_dir)
    x_val, y_val = load_one(val_dir)
    return x_train, y_train, x_val, y_val


def load_training_arrays(
    dataset_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load train/validation data, preferring the notebook archive layout.

    dataset_dir defaults to settings.DATASET_DIR. In Colab, pass the Drive
    folder that holds Train.zip, Validation.zip and split_manifest.csv (the
    notebook's DATA_DIR).
    """
    _check_settings_match_notebook()

    class_names = list(NOTEBOOK_CLASSES)
    explicit_dir = dataset_dir is not None
    dataset_dir = Path(dataset_dir) if explicit_dir else Path(settings.DATASET_DIR)
    manifest_exists = any(
        path.name.lower() == "split_manifest.csv"
        for path in dataset_dir.iterdir()
    ) if dataset_dir.is_dir() else False

    if manifest_exists:
        train_root, val_root, manifest_path = _extract_notebook_archives(dataset_dir)
        return _load_manifest_splits(
            train_root, val_root, manifest_path, class_names
        )

    train_dir = dataset_dir / "train" if explicit_dir else Path(settings.TRAIN_DIR)
    val_dir = dataset_dir / "validation" if explicit_dir else Path(settings.VAL_DIR)
    return _load_folder_splits(train_dir, val_dir, class_names)


def _make_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
):
    """Create tf.data pipelines matching the notebook's scale/augment order."""
    import tensorflow as tf

    seed = settings.RANDOM_SEED
    batch_size = settings.BATCH_SIZE

    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomBrightness(0.1, value_range=(0.0, 1.0)),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augment",
    )

    def scale(images, labels):
        # Notebook cell 8: pure TensorFlow /255, applied per image before
        # batching (normalize() is checked against this in the parity check).
        return tf.cast(images, tf.float32) / 255.0, labels

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(y_train), seed=seed, reshuffle_each_iteration=True)
        .map(scale, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .map(
            lambda images, labels: (
                tf.clip_by_value(augment(images, training=True), 0.0, 1.0),
                labels,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .map(scale)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds


def _class_weights(y_train: np.ndarray, num_classes: int) -> dict[int, float]:
    counts = np.bincount(y_train, minlength=num_classes)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise RuntimeError(f"Training data has no images for class indices: {missing}")
    total = len(y_train)
    return {
        index: float(total / (num_classes * count))
        for index, count in enumerate(counts)
    }


def _fit_model(
    model,
    train_ds,
    val_ds,
    class_weight: dict[int, float],
    checkpoint_path: Path,
    learning_rate: float,
    epochs: int,
    patience: int,
    initial_value_threshold: float | None = None,
):
    """Compile and fit one training stage using notebook callback settings."""
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            initial_value_threshold=initial_value_threshold,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7
        ),
    ]
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    ).history


def _combine_histories(*histories) -> dict[str, list[float]]:
    keys = ("accuracy", "val_accuracy", "loss", "val_loss")
    return {
        key: [float(value) for history in histories for value in history[key]]
        for key in keys
    }


def _history_floats(history: dict) -> dict[str, list[float]]:
    """Notebook cell 14 stores every history key (including lr) as floats."""
    return {key: [float(value) for value in values] for key, values in history.items()}


def _save_curves(name: str, history: dict, output_dir: Path) -> None:
    """Accuracy/loss curves, as in notebook cell 14."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot(history[metric], label="train")
        ax.plot(history["val_" + metric], label="validation")
        ax.set_title(f"{name} {metric}")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.savefig(output_dir / f"{name}_curves.png", dpi=150)
    plt.close(fig)


def _save_class_indices(output_dir: Path) -> Path:
    """Notebook cell 14: {app display name: output index}."""
    mapping = {name: index for index, name in enumerate(NOTEBOOK_APP_NAMES)}
    path = output_dir / "class_indices.json"
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return path


def _evaluate_macro_f1(
    model, val_ds, y_val: np.ndarray
) -> tuple[float, float, np.ndarray]:
    from sklearn.metrics import accuracy_score, f1_score

    predictions = model.predict(val_ds, verbose=0).argmax(axis=1)
    return (
        float(accuracy_score(y_val, predictions)),
        float(f1_score(y_val, predictions, average="macro")),
        predictions,
    )


def train(epochs_custom: int = 60, epochs_mobilenet_head: int = 15,
          epochs_mobilenet_finetune: int = 30,
          dataset_dir: str | Path | None = None,
          output_dir: str | Path | None = None) -> dict[str, object]:
    """Train both models, select by validation macro F1, and export winner.

    dataset_dir: defaults to settings.DATASET_DIR (notebook's DATA_DIR).
    output_dir:  defaults to settings.SAVED_MODELS_DIR (notebook's OUT_DIR).
                 The winner is written to <output_dir>/riceguard_model.keras,
                 which is settings.MODEL_PATH when output_dir is the default.
    """
    import tensorflow as tf
    import pandas as pd
    from sklearn.metrics import classification_report

    from model.model_builder import build_custom_cnn, build_mobilenet_v2

    if not tf.config.list_physical_devices("GPU"):
        print("WARNING: No GPU detected. In Colab, select Runtime > Change runtime type > T4 GPU.")

    _check_settings_match_notebook()
    tf.keras.utils.set_random_seed(NOTEBOOK_SEED)
    class_names = list(NOTEBOOK_CLASSES)
    num_classes = len(class_names)

    x_train, y_train, x_val, y_val = load_training_arrays(dataset_dir)
    if len(x_train) == 0 or len(x_val) == 0:
        raise RuntimeError("Training and validation sets must both contain images.")

    print(f"Training images: {len(x_train)} | Validation images: {len(x_val)}")
    print("Training class counts:", dict(zip(class_names, np.bincount(y_train, minlength=num_classes))))

    train_ds, val_ds = _make_datasets(x_train, y_train, x_val, y_val)
    weights = _class_weights(y_train, num_classes)
    print("Class weights:", weights)

    output_dir = Path(output_dir) if output_dir is not None else Path(settings.SAVED_MODELS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    custom_path = output_dir / "custom_cnn.keras"
    mobile_path = output_dir / "mobilenet_v2.keras"

    # 1. Custom CNN: exact architecture and schedule from notebook cell 10.
    custom_model = build_custom_cnn(num_classes)
    custom_model.summary()
    custom_history_raw = _fit_model(
        custom_model, train_ds, val_ds, weights, custom_path,
        learning_rate=1e-3, epochs=epochs_custom, patience=12,
    )
    custom_history = _history_floats(custom_history_raw)
    del custom_model
    tf.keras.backend.clear_session()

    # 2. MobileNetV2: train frozen head, then fine-tune the last 60 base layers.
    mobile_model, base = build_mobilenet_v2(num_classes)
    mobile_model.summary()
    head_history_raw = _fit_model(
        mobile_model, train_ds, val_ds, weights, mobile_path,
        learning_rate=1e-3, epochs=epochs_mobilenet_head, patience=5,
    )

    best_head_val_loss = min(float(value) for value in head_history_raw["val_loss"])
    base.trainable = True
    for layer in base.layers[:-60]:
        layer.trainable = False

    fine_history_raw = _fit_model(
        mobile_model, train_ds, val_ds, weights, mobile_path,
        learning_rate=1e-5, epochs=epochs_mobilenet_finetune, patience=8,
        initial_value_threshold=best_head_val_loss,
    )
    mobile_history = _combine_histories(head_history_raw, fine_history_raw)
    del mobile_model, base
    tf.keras.backend.clear_session()

    # 3. Compare the saved best checkpoints on validation only.
    candidates = {
        "custom_cnn": (custom_path, custom_history),
        "mobilenet_v2": (mobile_path, mobile_history),
    }
    results: dict[str, dict[str, float]] = {}
    for name, (checkpoint, history) in candidates.items():
        candidate = tf.keras.models.load_model(checkpoint)
        val_accuracy, val_macro_f1, predictions = _evaluate_macro_f1(candidate, val_ds, y_val)
        results[name] = {
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
        }
        print(f"\n=== {name} ===")
        print(classification_report(y_val, predictions, target_names=class_names,
                                    digits=3, zero_division=0))

        _save_curves(name, history, output_dir)
        history_path = output_dir / f"{name}_history.json"
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        del candidate
        tf.keras.backend.clear_session()

    comparison = pd.DataFrame(results).T
    comparison_path = output_dir / "validation_comparison.csv"
    comparison.to_csv(comparison_path)
    print("\nValidation comparison:\n", comparison)

    best_name = comparison["val_macro_f1"].idxmax()
    best_checkpoint = candidates[best_name][0]
    final_model_path = output_dir / "riceguard_model.keras"
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best_checkpoint, final_model_path)
    class_indices_path = _save_class_indices(output_dir)

    summary = {
        "selected_model": best_name,
        "validation_results": results,
        "model_path": str(final_model_path),
        "class_indices_path": str(class_indices_path),
        "comparison_path": str(comparison_path),
    }
    print("\nSelected model:", best_name)
    print("Exported model:", final_model_path)
    print("Exported class mapping:", class_indices_path)
    print("Validation accuracy >= 90%:", results[best_name]["val_accuracy"] >= 0.90)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-dir", help="folder with Train.zip, Validation.zip, split_manifest.csv")
    parser.add_argument("--output-dir", help="where models, histories and class_indices.json go")
    args = parser.parse_args()
    train(dataset_dir=args.dataset_dir, output_dir=args.output_dir)