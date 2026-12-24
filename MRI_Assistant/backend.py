"""Backend utilities for the MRI Assistant educational prototype."""
from pathlib import Path
import hashlib
import io
import sqlite3
from datetime import datetime

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mri_model.joblib"
HISTORY_DB = BASE_DIR / "mri_history.db"
IMAGE_SIZE = (128, 128)


def extract_features(image):
    """Convert an uploaded image/PIL image to a HOG feature vector."""
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    elif hasattr(image, "read"):
        image = Image.open(image)
    image = image.convert("L").resize(IMAGE_SIZE)
    pixels = np.asarray(image, dtype=np.uint8)
    features = hog(
        pixels,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )
    return features.reshape(1, -1)


def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Add your MRI images to dataset/<class>/ "
            "and run: python train_model.py"
        )
    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or "models" not in artifact:
        raise ValueError("The saved model artifact has an unsupported format.")
    return artifact


def predict_image(image, artifact=None):
    """Return real predictions from trained models; never fabricates confidence."""
    artifact = artifact or load_model_bundle()
    features = extract_features(image)
    results = {}
    for model_name, model in artifact["models"].items():
        predicted = model.predict(features)[0]
        results[model_name] = str(predicted)
    selected_name = artifact.get("selected_model", next(iter(results)))
    return {
        "predicted_class": results[selected_name],
        "selected_model": selected_name,
        "model_predictions": results,
    }


def init_history():
    with sqlite3.connect(HISTORY_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                model_name TEXT NOT NULL
            )
        """)


def save_history(filename, result):
    init_history()
    with sqlite3.connect(HISTORY_DB) as conn:
        conn.execute(
            "INSERT INTO analyses (created_at, filename, predicted_class, model_name) VALUES (?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), filename,
             result["predicted_class"], result["selected_model"]),
        )


def get_history(limit=200):
    init_history()
    with sqlite3.connect(HISTORY_DB) as conn:
        rows = conn.execute(
            "SELECT created_at, filename, predicted_class, model_name "
            "FROM analyses ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return rows


def image_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
