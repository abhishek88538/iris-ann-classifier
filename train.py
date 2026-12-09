"""Train and export the Iris species ANN classifier and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COLUMN = "species"
DATA_PATH = Path("data/Iris_dataset_classification.csv")
ARTIFACTS_DIR = Path("artifacts")


def train_and_export() -> None:
    """Train the Keras ANN on the Iris dataset and save model artifacts."""
    tf.keras.utils.set_random_seed(42)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy()

    encoder = LabelEncoder()
    y_int = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_int, test_size=0.20, random_state=42, stratify=y_int
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    num_classes = len(encoder.classes_)
    y_train_cat = to_categorical(y_train, num_classes=num_classes)
    y_test_cat = to_categorical(y_test, num_classes=num_classes)

    model = Sequential(
        [
            Input(shape=(len(FEATURE_COLUMNS),)),
            Dense(16, activation="relu"),
            Dense(8, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        X_train_scaled,
        y_train_cat,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        verbose=0,
    )

    test_loss, test_acc = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
    y_pred_probs = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(ARTIFACTS_DIR / "iris_ann.keras")

    weights = model.get_weights()
    np.savez(
        ARTIFACTS_DIR / "ann_weights.npz",
        **{f"arr_{idx}": arr for idx, arr in enumerate(weights)},
    )

    preprocess_payload = {
        "feature_names": FEATURE_COLUMNS,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classes": encoder.classes_.tolist(),
    }
    (ARTIFACTS_DIR / "preprocess.json").write_text(
        json.dumps(preprocess_payload, indent=2), encoding="utf-8"
    )

    report = classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_.tolist(),
        output_dict=True,
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics_payload = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "keras_test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "classes": encoder.classes_.tolist(),
        "classification_report": report,
        "confusion_matrix": cm,
        "history": {
            "accuracy": [float(v) for v in history.history["accuracy"]],
            "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
            "loss": [float(v) for v in history.history["loss"]],
            "val_loss": [float(v) for v in history.history["val_loss"]],
        },
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    print(f"Saved model and artifacts to {ARTIFACTS_DIR.resolve()}")
    print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")


if __name__ == "__main__":
    train_and_export()

