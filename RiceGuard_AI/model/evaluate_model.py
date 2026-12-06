"""Test-set evaluation. Owner: Member 4. Run once, at the very end."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import settings
from preprocessing.image_preprocessing import preprocess_pil_image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

FOLDER_ALIASES: dict[str, list[str]] = {
    "Healthy Rice Leaf": ["Healthy Rice Leaf", "Healthy", "healthy", "healthy_rice_leaf"],
    "Healthy": ["Healthy", "Healthy Rice Leaf", "healthy", "healthy_rice_leaf"],
    "healthy": ["healthy", "Healthy", "Healthy Rice Leaf", "healthy_rice_leaf"],
    "Bacterial Leaf Blight": ["Bacterial Leaf Blight", "bacterial_leaf_blight"],
    "bacterial_leaf_blight": ["bacterial_leaf_blight", "Bacterial Leaf Blight"],
    "Brown Spot": ["Brown Spot", "brown_spot"],
    "brown_spot": ["brown_spot", "Brown Spot"],
    "Rice Blast": ["Rice Blast", "leaf_blast", "rice_blast"],
    "leaf_blast": ["leaf_blast", "Rice Blast", "rice_blast"],
    "rice_blast": ["rice_blast", "Rice Blast", "leaf_blast"],
}


def evaluate(model_path=settings.MODEL_PATH, test_dir=settings.TEST_DIR) -> dict:
    """Return accuracy, per-class precision/recall/F1, confusion matrix (sklearn)."""
    import tensorflow as tf

    model_file = Path(model_path)
    test_root = Path(test_dir)

    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    if not test_root.exists():
        raise FileNotFoundError(f"Test directory not found: {test_root}")

    # Load class_indices.json ({class_name: index})
    indices_path = Path(
        getattr(
            settings,
            "CLASS_INDICES_PATH",
            model_file.parent / "class_indices.json",
        )
    )
    if indices_path.exists():
        with indices_path.open("r", encoding="utf-8") as f:
            class_to_index: dict[str, int] = {
                str(k): int(v) for k, v in json.load(f).items()
            }
    elif hasattr(settings, "load_class_mapping"):
        class_to_index = {
            str(k): int(v) for k, v in settings.load_class_mapping().items()
        }
    else:
        raise FileNotFoundError(f"class_indices.json not found: {indices_path}")

    ordered_items = sorted(class_to_index.items(), key=lambda item: item[1])
    ordered_indices = [idx for _, idx in ordered_items]
    display_map = getattr(settings, "CLASS_DISPLAY_NAMES", {})
    class_names = [
        display_map.get(name, name) for name, _ in ordered_items
    ]

    # Collect test images WITHOUT shuffling (deterministic sorted order)
    image_paths: list[Path] = []
    y_true_list: list[int] = []

    for raw_class_name, class_idx in ordered_items:
        candidates = FOLDER_ALIASES.get(raw_class_name, [raw_class_name])
        class_dir = next(
            (test_root / name for name in candidates if (test_root / name).exists()),
            None,
        )
        if class_dir is None:
            raise FileNotFoundError(
                f"Missing test class directory for '{raw_class_name}' in {test_root}"
            )

        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                image_paths.append(img_path)
                y_true_list.append(class_idx)

    if not image_paths:
        raise ValueError(f"No valid test images found in {test_root}")

    # Preprocess using the shared preprocessing contract ([0, 1], 224x224x3)
    batches = []
    for img_path in image_paths:
        with Image.open(img_path) as img:
            x = np.asarray(preprocess_pil_image(img), dtype=np.float32)
            if x.ndim == 3:
                x = np.expand_dims(x, axis=0)
            batches.append(x)

    x_test = np.concatenate(batches, axis=0)
    y_true = np.array(y_true_list, dtype=np.int64)

    # Load trained Keras model and run inference once
    model = tf.keras.models.load_model(str(model_file))
    preds = model.predict(x_test, batch_size=32, verbose=0)
    y_pred = np.argmax(preds, axis=1)

    # Compute sklearn metrics
    acc = float(accuracy_score(y_true, y_pred))
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=ordered_indices,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=ordered_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=ordered_indices)

    per_class = {
        class_names[i]: {
            "precision": round(float(precisions[i]), 6),
            "recall": round(float(recalls[i]), 6),
            "f1": round(float(f1s[i]), 6),
            "support": int(supports[i]),
        }
        for i in range(len(class_names))
    }

    return {
        "accuracy": round(acc, 6),
        "class_names": class_names,
        "per_class": per_class,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true)),
    }


def plot_confusion_matrix(cm, class_names, out_path) -> None:
    """Save a confusion-matrix PNG with matplotlib."""
    cm_array = np.asarray(cm)
    output_file = Path(out_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    im = ax.imshow(cm_array, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="RiceGuard AI - Test Set Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm_array.max() / 2.0 if cm_array.size > 0 else 0.0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm_array[i, j])}",
                ha="center",
                va="center",
                color="white" if cm_array[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_file, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    results = evaluate()

    out_dir = Path("reports/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "test_evaluation_metrics.json"
    cm_path = out_dir / "confusion_matrix.png"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_confusion_matrix(
        cm=results["confusion_matrix"],
        class_names=results["class_names"],
        out_path=cm_path,
    )

    print(f"Test Accuracy: {results['accuracy']:.4f} (n={results['num_samples']})")
    for cls_name, m in results["per_class"].items():
        print(
            f"  {cls_name}: Precision={m['precision']:.4f}, "
            f"Recall={m['recall']:.4f}, F1={m['f1']:.4f} (n={m['support']})"
        )
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")