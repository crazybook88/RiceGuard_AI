"""Training pipeline (Colab). Owner: Member 3. Never imported by app/ or main.py.

What this script does:
  1. Reads Member 1's dataset/train and dataset/validation folders.
  2. Applies Member 2's shared to_rgb_resized() and normalize() to every image.
  3. Trains the Custom CNN from model_builder.py.
  4. Saves two files for Member 4:
        riceguard_model.keras
        class_indices.json

Only train/ and validation/ are used here. test/ is never touched;
Member 4 evaluates on it once for the final report.

Preprocessing contract (agreed with Member 2):
  - PREPROCESS_MODE = "rescale" (pixels / 255, range 0 to 1)
  - No Rescaling layer inside the model; normalize() divides by 255 exactly once.
  - Training uses to_rgb_resized() + normalize() from preprocessing/image_preprocessing.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from config import settings


_REQUIRED_MODE = "rescale"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _check_class_folders(directory, class_names):
    """Make sure the folder names match settings.CLASS_NAMES exactly."""
    found = sorted(p.name for p in directory.iterdir() if p.is_dir())
    if sorted(class_names) != found:
        raise ValueError(
            f"Folders in {directory} are {found}, but settings.CLASS_NAMES "
            f"is {sorted(class_names)}. They must match."
        )


def _count_images_per_class(directory, class_names):
    """Return a list of image counts, one per class (same order as class_names)."""
    counts = []
    for name in class_names:
        count = 0
        for f in (directory / name).iterdir():
            if f.suffix.lower() in _IMAGE_EXTS:
                count += 1
        counts.append(count)
    return counts


def make_datasets():
    """Return (train_ds, val_ds) TensorFlow datasets.

    Every image goes through Member 2's shared to_rgb_resized() and
    normalize() (parity rule with the Streamlit app).
    """
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    from preprocessing.image_preprocessing import to_rgb_resized, normalize

    class_names = list(settings.CLASS_NAMES)
    train_dir = Path(settings.TRAIN_DIR)
    val_dir = Path(settings.VAL_DIR)

    for d in (train_dir, val_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {d}")
        _check_class_folders(d, class_names)

    batch_size = int(getattr(settings, "BATCH_SIZE", 32))
    seed = int(getattr(settings, "SEED", 42))
    image_size = (int(settings.IMG_SIZE[0]), int(settings.IMG_SIZE[1]))
    img_h, img_w = image_size

    def _preprocess_numpy(images_np):
        # Runs in eager Python (via tf.numpy_function), so NumPy/PIL are allowed.
        batch = []
        for img in images_np:
            pil_img = Image.fromarray(img.astype("uint8"), mode="RGB")
            pil_img = to_rgb_resized(pil_img, (img_h, img_w))
            batch.append(np.asarray(pil_img, dtype=np.float32))
        arr = np.stack(batch, axis=0).astype(np.float32)
        arr = normalize(arr).astype(np.float32)
        return arr

    def load(directory, shuffle):
        ds = tf.keras.utils.image_dataset_from_directory(
            directory,
            labels="inferred",
            label_mode="int",
            class_names=class_names,
            color_mode="rgb",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
        )

        def apply_shared_preprocessing(images, labels):
            images = tf.numpy_function(
                _preprocess_numpy, [images], tf.float32
            )
            images.set_shape((None, img_h, img_w, 3))
            return images, labels

        return ds.map(apply_shared_preprocessing)

    train_ds = load(train_dir, shuffle=True).prefetch(tf.data.AUTOTUNE)
    val_ds = load(val_dir, shuffle=False).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def save_class_indices(class_names):
    """Write settings.CLASS_INDICES_PATH as {class_name: index}."""
    path = Path(settings.CLASS_INDICES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for i, name in enumerate(class_names):
        mapping[name] = i
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print("Saved class indices ->", path)


def plot_history(history, out_path, title):
    """Save a side-by-side accuracy/loss plot from the training history."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["accuracy"], label="train")
    ax1.plot(history["val_accuracy"], label="validation")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(history["loss"], label="train")
    ax2.plot(history["val_loss"], label="validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved training curves ->", out_path)


def train(epochs=30):
    """Train the Custom CNN and export the model + class_indices.json."""
    import tensorflow as tf
    from model.model_builder import build_custom_cnn

    if not hasattr(settings, "PREPROCESS_MODE"):
        raise AttributeError("settings.PREPROCESS_MODE is missing in config/settings.py.")
    if settings.PREPROCESS_MODE != _REQUIRED_MODE:
        raise ValueError(
            f"Custom CNN needs settings.PREPROCESS_MODE == '{_REQUIRED_MODE}', "
            f"but it is '{settings.PREPROCESS_MODE}'."
        )

    seed = int(getattr(settings, "SEED", 42))
    tf.keras.utils.set_random_seed(seed)

    class_names = list(settings.CLASS_NAMES)
    num_classes = len(class_names)
    train_dir = Path(settings.TRAIN_DIR)

    train_ds, val_ds = make_datasets()

    counts = _count_images_per_class(train_dir, class_names)
    total = sum(counts)
    if total == 0:
        raise RuntimeError("No training images found. Check settings.TRAIN_DIR.")
    if 0 in counts:
        empty = [class_names[i] for i, c in enumerate(counts) if c == 0]
        raise RuntimeError(f"These classes have no training images: {empty}")

    class_weight = {i: total / (num_classes * c) for i, c in enumerate(counts)}
    print("Training counts:", dict(zip(class_names, counts)))
    print("Class weights:", {class_names[i]: round(w, 3) for i, w in class_weight.items()})

    model = build_custom_cnn(num_classes)
    model.summary()

    model_path = Path(settings.MODEL_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    best_model = tf.keras.models.load_model(model_path)
    val_loss, val_accuracy = best_model.evaluate(val_ds, verbose=0)

    plot_history(history.history, str(model_path.with_suffix(".png")),
                 "RiceGuard - Custom CNN")
    history_path = model_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    print("Saved history ->", history_path)

    save_class_indices(class_names)

    results = {"val_loss": float(val_loss), "val_accuracy": float(val_accuracy)}
    print("Validation results (own run):", results)
    return results


if __name__ == "__main__":
    train()