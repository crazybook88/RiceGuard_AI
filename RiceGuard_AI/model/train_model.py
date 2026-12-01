"""Training pipeline (Colab). Owner: Member 3. Never imported by app/ or main.py."""
from __future__ import annotations

from config import settings


def make_datasets():
    """Build train/val tf.data pipelines from dataset/train and dataset/validation,
    applying preprocessing.image_preprocessing.normalize (parity rule)."""
    # TODO (Member 3): keep class order consistent with settings.CLASS_NAMES.
    raise NotImplementedError


def save_class_indices(class_names) -> None:
    """Write settings.CLASS_INDICES_PATH as {class_name: index}."""
    # TODO (Member 3)
    raise NotImplementedError


def train(model_type: str = "mobilenetv2", epochs: int = 20) -> None:
    """Fit with callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau),
    plot history, export settings.MODEL_PATH (.keras) + class_indices.json."""
    # TODO (Member 3): report ONLY real numbers produced by your own runs.
    raise NotImplementedError


if __name__ == "__main__":
    train()


"""Training pipeline (Colab). Owner: Member 3. Never imported by app/ or main.py.

BIG PICTURE (read this first)
-----------------------------
This script takes Member 1's cleaned/split images, feeds them (via Member 2's shared
preprocessing) into a model from model_builder.py, trains it, and exports two files
for Member 4:
    riceguard_model.keras   -> the trained model
    class_indices.json      -> {class_name: index}, so predictions can be turned back
                               into names like "Brown Spot"

Flow of train():
  check settings -> load data -> compute class weights -> build model -> fit
  -> reload best checkpoint -> plot curves -> save files -> print validation results

Only train/ and validation/ are used here. test/ is never touched: Member 4 evaluates
on it exactly once for the final report (required by the proposal).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from config import settings

# Optional settings: getattr(obj, name, default) uses the default if Member 2 has not
# defined that name in config/settings.py. Safe while the other files are unfinished.
TRAIN_DIR = Path(getattr(settings, "TRAIN_DIR", "dataset/train"))
VAL_DIR = Path(getattr(settings, "VAL_DIR", "dataset/validation"))
BATCH_SIZE = int(getattr(settings, "BATCH_SIZE", 32))  # images processed per training step
SEED = int(getattr(settings, "SEED", 42))              # fixed seed -> reproducible runs

# Which normalisation each model needs (see model_builder.py). train() refuses to run
# if settings.PREPROCESS_MODE does not match, preventing a silent train/inference mismatch.
_EXPECTED_MODE = {"mobilenetv2": "mobilenet_v2", "cnn": "rescale"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _check_class_folders(directory: Path, class_names) -> None:
    """Fail early if folder names differ from settings.CLASS_NAMES.

    Without this, a typo or a renamed class would silently produce a model whose
    output indices mean the wrong disease.
    """
    found = sorted(p.name for p in directory.iterdir() if p.is_dir())
    if sorted(class_names) != found:
        raise ValueError(
            f"Class folders in {directory} {found} do not match "
            f"settings.CLASS_NAMES {sorted(class_names)}."
        )


def _class_counts(directory: Path, class_names) -> list[int]:
    """Count images per class, in the same order as class_names (used for class weights)."""
    return [
        sum(1 for f in (directory / name).iterdir() if f.suffix.lower() in _IMAGE_EXTS)
        for name in class_names
    ]


# ---------------------------------------------------------------------------
# Step 1: data loading
# ---------------------------------------------------------------------------
def make_datasets():
    """Build train/val tf.data pipelines from dataset/train and dataset/validation,
    applying preprocessing.image_preprocessing.normalize (parity rule).

    "Parity rule": the app normalises uploaded photos with the same shared function,
    so the model sees identically scaled pixels in training and in real use.
    Returns (train_ds, val_ds). Each yields (batch_of_images, batch_of_integer_labels).
    """
    import numpy as np
    import tensorflow as tf
    from preprocessing.image_preprocessing import normalize  # Member 2's shared module

    # Class order is fixed by settings.CLASS_NAMES. Label 0 = first name, 1 = second...
    # The same order is written to class_indices.json, so training and app agree.
    class_names = list(settings.CLASS_NAMES)
    for d in (TRAIN_DIR, VAL_DIR):
        if not d.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {d}")
        _check_class_folders(d, class_names)

    def load(directory: Path, shuffle: bool):
        # Reads images from folders named after each class (folder name = label).
        return tf.keras.utils.image_dataset_from_directory(
            directory,
            labels="inferred",
            label_mode="int",                    # integer labels -> matches the loss in model_builder.py
            class_names=class_names,             # forces our class order
            color_mode="rgb",
            image_size=tuple(settings.IMG_SIZE), # resizes to e.g. 224x224
            batch_size=BATCH_SIZE,
            shuffle=shuffle,                     # shuffle training data each epoch; keep validation fixed
            seed=SEED,
        )

    def apply_normalize(images, labels):
        # `images` is a float32 batch with values 0-255. We hand it to the shared
        # normalize() function. tf.numpy_function lets that (NumPy-based) function run
        # inside the tf.data pipeline. If normalize() expects a different input,
        # this is the ONE place to adapt.
        x = tf.numpy_function(
            lambda a: np.asarray(normalize(a), dtype=np.float32), [images], tf.float32
        )
        x.set_shape(images.shape)  # numpy_function loses shape info; restore it for Keras
        return x, labels

    autotune = tf.data.AUTOTUNE  # let TensorFlow choose how many parallel workers to use
    train_ds = load(TRAIN_DIR, shuffle=True).map(apply_normalize, num_parallel_calls=autotune)
    val_ds = load(VAL_DIR, shuffle=False).map(apply_normalize, num_parallel_calls=autotune)
    # prefetch: prepare the next batch on the CPU while the GPU trains on the current one
    return train_ds.prefetch(autotune), val_ds.prefetch(autotune)


# ---------------------------------------------------------------------------
# Step 2: saving the class index file
# ---------------------------------------------------------------------------
def save_class_indices(class_names) -> None:
    """Write settings.CLASS_INDICES_PATH as {class_name: index}.

    Example output: {"Healthy Rice Leaf": 0, "Bacterial Leaf Blight": 1, ...}
    The model outputs numbers; Member 4's predict.py uses this file to convert the
    highest-probability index back into a readable disease name.
    """
    path = Path(settings.CLASS_INDICES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if it doesn't exist
    mapping = {name: i for i, name in enumerate(class_names)}
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"Saved class indices -> {path}")


# ---------------------------------------------------------------------------
# Step 3 (helper): training curves for the report
# ---------------------------------------------------------------------------
def _plot_history(history: dict, out_path: Path, title: str) -> None:
    """Save accuracy and loss curves (train vs validation) as a PNG.

    How to read them: if train accuracy keeps rising while validation accuracy stalls
    or drops, the model is overfitting. Include these plots in the final report.
    """
    import matplotlib
    matplotlib.use("Agg")  # draw to a file without needing a display (works in Colab/servers)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        ax.plot(history[key], label=f"train {key}")
        ax.plot(history[f"val_{key}"], label=f"val {key}")
        ax.set_xlabel("Epoch")  # one epoch = one full pass over the training data
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")


# ---------------------------------------------------------------------------
# Step 4: the main training function
# ---------------------------------------------------------------------------
def train(model_type: str = "mobilenetv2", epochs: int = 20,
          fine_tune_epochs: int = 10, export_final: bool = True) -> dict:
    """Fit with callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau),
    plot history, export settings.MODEL_PATH (.keras) + class_indices.json.

    model_type:       'mobilenetv2' or 'cnn'.
    epochs:           max epochs (for MobileNetV2: head-training phase).
    fine_tune_epochs: extra epochs for MobileNetV2 fine-tuning (ignored for 'cnn').
    export_final:     also copy the best model to settings.MODEL_PATH. Set False while
                      comparing models, then export the winner.
    """
    import tensorflow as tf
    from model.model_builder import build_custom_cnn, build_mobilenetv2, unfreeze_for_finetuning

    # --- Safety checks before spending GPU time -------------------------------
    if model_type not in _EXPECTED_MODE:
        raise ValueError(f"model_type must be one of {list(_EXPECTED_MODE)}")
    if settings.PREPROCESS_MODE != _EXPECTED_MODE[model_type]:
        raise ValueError(
            f"{model_type} needs settings.PREPROCESS_MODE == '{_EXPECTED_MODE[model_type]}', "
            f"but it is '{settings.PREPROCESS_MODE}'. Agree this with Member 2 first."
        )

    tf.keras.utils.set_random_seed(SEED)  # makes weight init/shuffling repeatable
    class_names = list(settings.CLASS_NAMES)
    num_classes = len(class_names)

    train_ds, val_ds = make_datasets()

    # --- Class weights (handles class imbalance) ------------------------------
    # If one disease has far fewer images, the model could ignore it and still score
    # well overall. Weight = total / (num_classes * count): rare classes get a bigger
    # weight, so mistakes on them cost more. Computed from real counts, never typed by hand.
    counts = _class_counts(TRAIN_DIR, class_names)
    total = sum(counts)
    class_weight = {i: total / (num_classes * c) for i, c in enumerate(counts)}
    print("Train counts:", dict(zip(class_names, counts)))
    print("Class weights:", {class_names[i]: round(w, 3) for i, w in class_weight.items()})

    # --- Output paths ---------------------------------------------------------
    # Each run saves to its own file (e.g. riceguard_model_cnn.keras) so training the
    # CNN and then MobileNetV2 doesn't overwrite one with the other.
    model_path = Path(settings.MODEL_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    run_path = model_path.with_name(f"{model_path.stem}_{model_type}.keras")

    def callbacks(initial_best=None):
        # Callbacks = automatic helpers that run at the end of every epoch.
        return [
            # Stop when validation loss hasn't improved for 5 epochs, and go back to the
            # best weights. Saves Colab GPU time and limits overfitting.
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            # Save the model file whenever validation loss reaches a new best.
            # initial_value_threshold: in phase 2 this is the best loss from phase 1,
            # so a worse first fine-tuning epoch can't overwrite the better saved model.
            tf.keras.callbacks.ModelCheckpoint(
                run_path, monitor="val_loss", save_best_only=True, initial_value_threshold=initial_best
            ),
            # If validation loss is stuck for 2 epochs, halve the learning rate to take
            # smaller, more careful steps.
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        ]

    # Each fit() call returns its own history; we join them so the plot shows both phases.
    merged: dict[str, list] = {}

    def merge(h):
        for k, v in h.history.items():
            merged.setdefault(k, []).extend(float(x) for x in v)

    # --- Training --------------------------------------------------------------
    if model_type == "mobilenetv2":
        # Phase 1: backbone frozen, train only the new classification head.
        model = build_mobilenetv2(num_classes, freeze_base=True)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                       callbacks=callbacks(), class_weight=class_weight)
        merge(h1)
        # Phase 2: unfreeze the top backbone layers and fine-tune at a tiny learning rate.
        if fine_tune_epochs > 0:
            best_so_far = min(h1.history["val_loss"])
            unfreeze_for_finetuning(model)
            h2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                           callbacks=callbacks(initial_best=best_so_far), class_weight=class_weight)
            merge(h2)
    else:
        # Custom CNN: single phase, trained from scratch.
        model = build_custom_cnn(num_classes)
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                      callbacks=callbacks(), class_weight=class_weight)
        merge(h)

    # --- Wrap-up ---------------------------------------------------------------
    # Reload the best saved checkpoint (best validation epoch, not necessarily the last
    # one) and measure it on the VALIDATION set. These are the numbers you may quote
    # for validation. Test-set numbers come only from Member 4.
    best_model = tf.keras.models.load_model(run_path)
    val_loss, val_acc = best_model.evaluate(val_ds, verbose=0)

    _plot_history(merged, run_path.with_suffix(".png"), f"RiceGuard - {model_type}")
    run_path.with_suffix(".history.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")

    save_class_indices(class_names)
    if export_final:
        # Copy to the exact filename in the architecture contract for Member 4.
        shutil.copy(run_path, model_path)
        print(f"Exported final model -> {model_path}")

    results = {"model_type": model_type, "val_loss": float(val_loss), "val_accuracy": float(val_acc)}
    print("Best-checkpoint validation results (own run):", results)
    return results


if __name__ == "__main__":
    # Runs when you execute `python model/train_model.py`. In Colab you will more
    # often call train("cnn", ...) / train("mobilenetv2", ...) from a notebook cell.
    train()
