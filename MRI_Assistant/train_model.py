"""Train traditional ML classifiers on HOG features from the local MRI dataset.

Expected folders:
dataset/
  glioma/
  meningioma/
  notumor/
  pituitary/

This dataset layout has no patient identifiers. The evaluation is image-level,
not patient-independent. Exact byte-identical files are grouped so they cannot
cross the train/test split.
"""
from pathlib import Path
import json
import sys
import warnings

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
IMAGE_SIZE = (128, 128)
TEST_FRACTION = 0.20
RANDOM_STATE = 42


def extract_feature(path):
    with Image.open(path) as image:
        image = image.convert("L").resize(IMAGE_SIZE)
        pixels = np.asarray(image, dtype=np.uint8)
    return hog(
        pixels, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm="L2-Hys",
        transform_sqrt=True, feature_vector=True
    )


def collect_dataset():
    paths, labels = [], []
    if not DATASET_DIR.exists():
        raise RuntimeError(f"Dataset folder not found: {DATASET_DIR}")
    class_dirs = sorted(p for p in DATASET_DIR.iterdir() if p.is_dir())
    class_dirs = [p for p in class_dirs if any(
        f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        for f in p.iterdir()
    )]
    if len(class_dirs) < 2:
        raise RuntimeError(
            "No supported MRI images found. Copy images into class folders "
            "inside dataset/ (glioma, meningioma, notumor, pituitary)."
        )
    for folder in class_dirs:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                try:
                    with Image.open(path) as im:
                        im.verify()
                    paths.append(path)
                    labels.append(folder.name)
                except (UnidentifiedImageError, OSError):
                    warnings.warn(f"Skipping unreadable image: {path}")
    if not paths:
        raise RuntimeError("No readable MRI images were found in dataset class folders.")
    return paths, np.asarray(labels)


def main():
    paths, labels = collect_dataset()
    print(f"Readable images: {len(paths)}")
    classes, counts = np.unique(labels, return_counts=True)
    print("Class counts:", dict(zip(classes.tolist(), counts.tolist())))

    print("Extracting HOG features...")
    features = np.vstack([extract_feature(p) for p in paths]).astype(np.float32)

    # Group byte-identical files. This prevents exact duplicates crossing splits.
    import hashlib
    hashes = []
    for path in paths:
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    group_map = {value: idx for idx, value in enumerate(sorted(set(hashes)))}
    groups = np.asarray([group_map[h] for h in hashes])

    # An exact duplicate appearing under different class labels is ambiguous.
    group_labels = {}
    for group, label in zip(groups, labels):
        if group in group_labels and group_labels[group] != label:
            raise RuntimeError(
                "An identical image occurs in more than one class folder. "
                "Resolve the conflicting labels before training."
            )
        group_labels[group] = label

    # Pick the stratified group fold closest to the requested 20% test fraction.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = list(splitter.split(features, labels, groups))
    train_idx, test_idx = min(
        candidates, key=lambda pair: abs(len(pair[1]) / len(labels) - TEST_FRACTION)
    )
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    crossing = len(train_groups.intersection(test_groups))
    if crossing:
        raise RuntimeError("Exact duplicate groups crossed the train/test split.")
    if set(labels[train_idx]) != set(classes) or set(labels[test_idx]) != set(classes):
        raise RuntimeError("A class is missing from train or test split; review dataset.")

    models = {
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE, class_weight="balanced", max_depth=None
        ),
    }

    trained, reports, matrices, metrics = {}, {}, {}, {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(features[train_idx], labels[train_idx])
        predictions = model.predict(features[test_idx])
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels[test_idx], predictions, average="macro", zero_division=0
        )
        metrics[name] = {
            "accuracy": float(accuracy_score(labels[test_idx], predictions)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
        }
        reports[name] = classification_report(
            labels[test_idx], predictions, labels=classes.tolist(),
            output_dict=True, zero_division=0
        )
        matrices[name] = confusion_matrix(
            labels[test_idx], predictions, labels=classes.tolist()
        ).tolist()
        trained[name] = model
        print(f"{name}: accuracy={metrics[name]['accuracy']:.4f}, "
              f"macro-F1={metrics[name]['f1_macro']:.4f}")

    selected = max(metrics, key=lambda name: metrics[name]["f1_macro"])
    evaluation = {
        "train_images": int(len(train_idx)),
        "test_images": int(len(test_idx)),
        "actual_test_size": float(len(test_idx) / len(labels)),
        "duplicate_groups_crossing_split": int(crossing),
        "train_class_counts": {
            str(k): int(v) for k, v in zip(*np.unique(labels[train_idx], return_counts=True))
        },
        "test_class_counts": {
            str(k): int(v) for k, v in zip(*np.unique(labels[test_idx], return_counts=True))
        },
        "patient_independent_validation_guaranteed": False,
        "validation_note": (
            "Patient IDs are not available. This is an image-level split; "
            "patient-independent evaluation cannot be guaranteed."
        ),
    }
    artifact = {
        "format_version": 1,
        "models": trained,
        "selected_model": selected,
        "metrics": metrics,
        "classification_reports": reports,
        "confusion_matrices": matrices,
        "classes": classes.tolist(),
        "evaluation": evaluation,
        "preprocessing": {
            "image_size": list(IMAGE_SIZE),
            "color_mode": "grayscale",
            "feature_extractor": "HOG",
            "orientations": 9,
            "pixels_per_cell": [8, 8],
            "cells_per_block": [2, 2],
        },
    }
    MODEL_DIR.mkdir(exist_ok=True)
    output = MODEL_DIR / "mri_model.joblib"
    joblib.dump(artifact, output, compress=3)
    print(f"\nSelected model by macro-F1: {selected}")
    print(f"Saved model artifact: {output}")
    print("Patient-independent validation guaranteed: False")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"TRAINING ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
