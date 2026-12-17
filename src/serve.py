"""Verified model loading and bounded raw-text inference."""
import hashlib
import io
import json
from pathlib import Path
import joblib
import numpy as np
from src import config
from src.evaluate import positive_class_scores
from src.preprocess import clean_text

MAX_INPUT_CHARS = 10_000


def load_verified_model(directory):
    directory = Path(directory).resolve()
    metadata = json.loads((directory / config.MODEL_METADATA_FILENAME).read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")
    if directory == config.MODELS_DIR.resolve() and metadata.get("frozen") is not True:
        raise ValueError("The canonical champion must be frozen.")
    binary = (directory / config.MODEL_ARTIFACT_FILENAME).read_bytes()
    digest = hashlib.sha256(binary).hexdigest()
    if digest != metadata.get("artifact_sha256"):
        raise ValueError("Model integrity check failed. Artifact and metadata fingerprints differ.")
    return joblib.load(io.BytesIO(binary)), metadata, digest


def predict_review(model, text):
    if not isinstance(text, str):
        raise ValueError("Enter a movie review before analysing.")
    used = text[:MAX_INPUT_CHARS]
    cleaned = clean_text(used)
    if not cleaned:
        raise ValueError("Enter a movie review before analysing.")
    if not any(character.isalpha() for character in cleaned):
        raise ValueError("Add review words alongside punctuation or emoji.")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("This model cannot provide probabilities. Select a calibrated or probability-based model.")
    label = str(model.predict([used])[0])
    score = float(positive_class_scores(model, [used])[0])
    if label not in config.CLASS_LABELS or not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("The model returned an invalid probability or label.")
    return {
        "label": label, "positive_probability": score,
        "model_probability": score if label == config.POSITIVE_LABEL else 1 - score,
        "text": used, "truncated": len(text) > MAX_INPUT_CHARS,
        "short": len(cleaned.split()) < 5,
    }
