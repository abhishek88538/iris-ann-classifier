"""Flask web application and REST API for the Iris Species ANN Classifier."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

app = Flask(__name__, static_folder="static", template_folder="templates")

SPECIES_META = {
    "setosa": {
        "emoji": "🌸",
        "label": "Iris Setosa",
        "color": "#10b981",
        "description": "Compact petals with relatively wide sepals; cleanly separable in feature space.",
    },
    "versicolor": {
        "emoji": "🌿",
        "label": "Iris Versicolor",
        "color": "#8b5cf6",
        "description": "Intermediate sepal and petal proportions bridging Setosa and Virginica.",
    },
    "virginica": {
        "emoji": "🌺",
        "label": "Iris Virginica",
        "color": "#06b6d4",
        "description": "Longest and widest petals among the three Iris flower species.",
    },
}


def _load_artifacts() -> tuple[dict, dict, object, dict | None]:
    """Load preprocessing metadata, metrics, and ANN model or exported weights."""
    preprocess = json.loads(
        (ARTIFACTS_DIR / "preprocess.json").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8")
    )

    keras_model = None
    weights_dict = None
    try:
        import tensorflow as tf  # type: ignore

        keras_model = tf.keras.models.load_model(ARTIFACTS_DIR / "iris_ann.keras")
    except Exception:
        npz_path = ARTIFACTS_DIR / "ann_weights.npz"
        if npz_path.exists():
            with np.load(npz_path) as data:
                weights_dict = {key: data[key] for key in data.files}

    return preprocess, metrics, keras_model, weights_dict


PREPROCESS, METRICS, KERAS_MODEL, WEIGHTS_DICT = _load_artifacts()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _predict_probs(features: list[float]) -> np.ndarray:
    """Standardize features and compute class probabilities with the ANN."""
    mean = np.array(PREPROCESS["mean"], dtype=np.float32)
    scale = np.array(PREPROCESS["scale"], dtype=np.float32)
    x_scaled = (np.array([features], dtype=np.float32) - mean) / scale

    if KERAS_MODEL is not None:
        return KERAS_MODEL.predict(x_scaled, verbose=0)[0]

    if WEIGHTS_DICT is not None:
        h1 = np.maximum(0.0, x_scaled @ WEIGHTS_DICT["arr_0"] + WEIGHTS_DICT["arr_1"])
        h2 = np.maximum(0.0, h1 @ WEIGHTS_DICT["arr_2"] + WEIGHTS_DICT["arr_3"])
        logits = h2 @ WEIGHTS_DICT["arr_4"] + WEIGHTS_DICT["arr_5"]
        return _softmax(logits)[0]

    raise RuntimeError("No trained ANN model or weights found in artifacts/.")


def _parse_features(payload: dict) -> tuple[list[float] | None, str | None]:
    """Validate and extract the four Iris measurements from JSON payload."""
    required = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    values: list[float] = []
    for field in required:
        if field not in payload:
            return None, f"Missing required field: {field}"
        try:
            val = float(payload[field])
        except (TypeError, ValueError):
            return None, f"Invalid numeric value for {field}"
        if not (0.0 < val <= 15.0):
            return None, f"{field.replace('_', ' ').title()} must be between 0.1 and 15.0 cm."
        values.append(val)
    return values, None


@app.route("/")
def home():
    """Render the main Iris ANN web interface."""
    accuracy_pct = round(float(METRICS.get("test_accuracy", 0.0)) * 100, 1)
    return render_template("index.html", accuracy_pct=accuracy_pct)


@app.route("/predict", methods=["POST"])
def predict():
    """Predict Iris species and probability breakdown from flower measurements."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Please provide flower measurements as JSON."}), 400

    features, err = _parse_features(data)
    if err or features is None:
        return jsonify({"error": err}), 400

    probs = _predict_probs(features)
    classes = PREPROCESS["classes"]
    pred_idx = int(np.argmax(probs))
    predicted_species = classes[pred_idx]

    breakdown = sorted(
        [
            {
                "species": cls,
                "percentage": round(float(prob) * 100, 2),
                "meta": SPECIES_META.get(cls, {}),
            }
            for cls, prob in zip(classes, probs)
        ],
        key=lambda item: item["percentage"],
        reverse=True,
    )

    primary_meta = SPECIES_META.get(
        predicted_species,
        {
            "emoji": "🌼",
            "label": f"Iris {predicted_species.capitalize()}",
            "color": "#8b5cf6",
            "description": "Predicted Iris species.",
        },
    )

    return jsonify(
        {
            "status": "success",
            "inputs": {
                "sepal_length": features[0],
                "sepal_width": features[1],
                "petal_length": features[2],
                "petal_width": features[3],
            },
            "predicted_species": predicted_species,
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "meta": primary_meta,
            "breakdown": breakdown,
        }
    )


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Return model architecture and test evaluation summary."""
    return jsonify(
        {
            "model_name": "TensorFlow/Keras ANN (4 -> 16 -> 8 -> 3)",
            "accuracy": f"{METRICS['test_accuracy'] * 100:.2f}%",
            "test_loss": round(float(METRICS["test_loss"]), 4),
            "train_samples": METRICS["train_samples"],
            "test_samples": METRICS["test_samples"],
            "species": METRICS["classes"],
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Iris ANN Web Server on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)

