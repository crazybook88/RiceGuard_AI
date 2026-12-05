"""Training pipeline (Colab). Owner: Member 3. Never imported by app/ or main.py.

What this script does:
  1. Reads Member 1's dataset/train and dataset/validation folders.
  2. Applies Member 2's shared to_rgb_resized() and normalize() to every image.
  3. Trains the Custom CNN from model_builder.py.
  4. Saves four outputs into settings.MODEL_PATH's folder:
        riceguard_model.keras
        class_indices.json
        riceguard_model.png           (training curves)
        riceguard_model.history.json  (per-epoch metrics)

Only train/ and validation/ are used here. test/ is never touched;
Member 4 evaluates on it once for the final report.

Preprocessing contract (agreed with Member 2):
  - PREPROCESS_MODE = "rescale" (pixels / 255, range 0 to 1)
  - No Rescaling layer inside the model; normalize() divides by 255 exactly once.
  - Training uses to_rgb_resized() + normalize() from preprocessing/image_preprocessing.py.

Tier-1 tuning (this version):
  - ReduceLROnPlateau: patience 4 (was 2), min_lr 1e-6 (was 1e-7).
  - EarlyStopping: patience 10.
  - Learning rate set in model_builder.py (1e-3).
  - image_size is a real tuple (Keras 3 compatible).
"""
from __future__ import annotations

import json
from pathlib import Path

from config import settings


_REQUIRED_MODE = "rescale"
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _check_class_folders(directory, class_names):
    """Raise if the folder names inside `directory` differ from class_names."""
    found = sorted(p.name for p in directory.iterdir() if p.is_dir())
    if sorted(class_names) != found:
        raise ValueError(
            f"Folders in {directory} are {found}, but settings.CLASS_NAMES "
            f"is {sorted(class_names)}. They must match exactly."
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


# ---------------------------------------------------------------------------
# Step 1: data loading (with Member 2's shared preprocessing)
# ---------------------------------------------------------------------------
def make_datasets():
    """Return (train_ds, val_ds) TensorFlow datasets.

    Every batch goes through:
      1. tf.keras.utils.image_dataset_from_directory  (decodes + resizes)
      2. Member 2's to_rgb_resized()                  (RGB + resize + EXIF + RGBA)
      3. Member 2's normalize()                       (values -> [0, 1])

    to_rgb_resized() and normalize() are wrapped in tf.numpy_function so
    TensorFlow doesn't try to graph-trace NumPy/PIL code.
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

    batch_size = int(getattr(settings, "BATCH_SIZE", 64))
    seed = int(getattr(settings, "SEED", 42))
    image_size = (int(settings.IMG_SIZE[0]), int(settings.IMG_SIZE[1]))
    img_h, img_w = image_size

    def _preprocess_numpy(images_np):
        batch = []
        for img in images_np:
            pil_img = Image.fromarray(img.astype("uint8"), mode="RGB")
            pil_img = to_rgb_resized(pil_img, (img_h, img_w))
            batch.append(np.asarray(pil_img, dtype=np.float32))
        arr = np.stack(batch, axis=0).astype(np.float32)
        return normalize(arr).astype(np.float32)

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
            images = tf.numpy_function(_preprocess_numpy, [images], tf.float32)
            images.set_shape((None, img_h, img_w, 3))
            return images, labels

        return ds.map(apply_shared_preprocessing)

    train_ds = load(train_dir, shuffle=True).prefetch(tf.data.AUTOTUNE)
    val_ds = load(val_dir, shuffle=False).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Step 2: class_indices.json
# ---------------------------------------------------------------------------
def save_class_indices(class_names):
    """Write settings.CLASS_INDICES_PATH as {class_name: index}."""
    path = Path(settings.CLASS_INDICES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {name: i for i, name in enumerate(class_names)}
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print("Saved class indices ->", path)


# ---------------------------------------------------------------------------
# Step 3: training curves
# ---------------------------------------------------------------------------
def plot_history(history, out_path, title):
    """Save side-by-side accuracy/loss plots from the training history."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(history["accuracy"], label="train")
    ax1.plot(history["val_accuracy"], label="validation")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history["loss"], label="train")
    ax2.plot(history["val_loss"], label="validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved training curves ->", out_path)


# ---------------------------------------------------------------------------
# Step 4: main training function
# ---------------------------------------------------------------------------
def train(epochs=50):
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

    # --- Class weights (handles class imbalance) ---
    counts = _count_images_per_class(train_dir, class_names)
    total = sum(counts)
    if total == 0:
        raise RuntimeError("No training images found. Check settings.TRAIN_DIR.")
    if 0 in counts:
        empty = [class_names[i] for i, c in enumerate(counts) if c == 0]
        raise RuntimeError(f"These classes have no training images: {empty}")

    #Temporary comment out
    #class_weight = {i: total / (num_classes * c) for i, c in enumerate(counts)}
    class_weight = None   # temporarily disabled for diagnostic
    print("Training counts:", dict(zip(class_names, counts)))
    if class_weight is None:
        print("Class weights: disabled (None)")
    else:
        print("Class weights:", {class_names[i]: round(w, 3) for i, w in class_weight.items()})

    # --- Build model ---
    model = build_custom_cnn(num_classes)
    model.summary()

    # --- Output paths ---
    model_path = Path(settings.MODEL_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Callbacks (Tier 1: patience=10 / patience=4, min_lr=1e-6) ---
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
        ),
    ]

    # --- Train ---
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    # --- Reload best checkpoint and evaluate on validation ---
    best_model = tf.keras.models.load_model(model_path)
    val_loss, val_accuracy = best_model.evaluate(val_ds, verbose=0)

    # --- Save plots and history ---
    plot_history(history.history, str(model_path.with_suffix(".png")),
                 "RiceGuard - Custom CNN (Tier 1)")
    history_path = model_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    print("Saved history ->", history_path)

    # --- Save class indices ---
    save_class_indices(class_names)

    results = {
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
    }
    print("Validation results (own run):", results)
    return results


if __name__ == "__main__":
    train()