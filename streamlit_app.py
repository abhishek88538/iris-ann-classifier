"""Streamlit web application for the Iris species ANN classifier."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ARTIFACTS_DIR = Path("artifacts")
DATA_PATH = Path("data/Iris_dataset_classification.csv")

PRESETS = {
    "Setosa": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    "Versicolor": {"sepal_length": 6.0, "sepal_width": 2.8, "petal_length": 4.5, "petal_width": 1.4},
    "Virginica": {"sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 5.6, "petal_width": 2.2},
}

SPECIES_DESCRIPTIONS = {
    "setosa": "Compact petals with relatively wide sepals; linearly separable from the other two species.",
    "versicolor": "Intermediate petal and sepal dimensions bridging Setosa and Virginica.",
    "virginica": "Longest and widest petals among the three Iris species.",
}

st.set_page_config(
    page_title="Iris species ANN classifier",
    page_icon=":material/eco:",
    layout="wide",
)


@st.cache_resource
def load_ann_model() -> tf.keras.Model:
    """Load the trained Keras ANN model once per server process."""
    return tf.keras.models.load_model(ARTIFACTS_DIR / "iris_ann.keras")


@st.cache_data
def load_preprocess() -> dict:
    """Load feature names, StandardScaler parameters, and class labels."""
    return json.loads((ARTIFACTS_DIR / "preprocess.json").read_text(encoding="utf-8"))


@st.cache_data
def load_metrics() -> dict:
    """Load saved test evaluation metrics and training history."""
    return json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the Iris dataset CSV."""
    return pd.read_csv(DATA_PATH)


def init_input_state() -> None:
    """Initialize slider defaults in session state."""
    defaults = PRESETS["Versicolor"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_name: str) -> None:
    """Update input feature sliders to a representative flower sample."""
    for key, val in PRESETS[preset_name].items():
        st.session_state[key] = val


def predict_species(
    model: tf.keras.Model, preprocess: dict, features: list[float]
) -> tuple[str, np.ndarray]:
    """Scale input features and return predicted species name and probabilities."""
    mean = np.array(preprocess["mean"], dtype=np.float32)
    scale = np.array(preprocess["scale"], dtype=np.float32)
    x_scaled = (np.array([features], dtype=np.float32) - mean) / scale
    probs = model.predict(x_scaled, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return preprocess["classes"][pred_idx], probs


init_input_state()
model = load_ann_model()
preprocess = load_preprocess()
metrics = load_metrics()
df = load_dataset()

st.title("Iris species ANN classifier", anchor=False)
st.caption(
    "TensorFlow/Keras 3-layer neural network (4 -> 16 -> 8 -> 3) trained on the Iris dataset."
)

predict_tab, perf_tab, data_tab = st.tabs(
    [
        ":material/psychology: Predict species",
        ":material/analytics: Model performance",
        ":material/table_chart: Dataset explorer",
    ],
    on_change="rerun",
)

with predict_tab:
    left_col, right_col = st.columns([1, 1.3], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Flower measurements", anchor=False)
            st.caption("Adjust measurements in centimeters or load a sample preset.")

            with st.container(horizontal=True):
                for name in PRESETS:
                    st.button(
                        f"{name} sample",
                        key=f"preset_{name}",
                        on_click=apply_preset,
                        args=(name,),
                    )

            sepal_length = st.slider(
                "Sepal length (cm)",
                min_value=4.0,
                max_value=8.0,
                step=0.1,
                key="sepal_length",
            )
            sepal_width = st.slider(
                "Sepal width (cm)",
                min_value=2.0,
                max_value=4.5,
                step=0.1,
                key="sepal_width",
            )
            petal_length = st.slider(
                "Petal length (cm)",
                min_value=1.0,
                max_value=7.0,
                step=0.1,
                key="petal_length",
            )
            petal_width = st.slider(
                "Petal width (cm)",
                min_value=0.1,
                max_value=2.6,
                step=0.1,
                key="petal_width",
            )

    features = [sepal_length, sepal_width, petal_length, petal_width]
    predicted_label, probs = predict_species(model, preprocess, features)
    confidence = float(np.max(probs))

    with right_col:
        with st.container(border=True):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.subheader("Prediction", anchor=False)
                st.badge(
                    f"Confidence {confidence:.1%}",
                    icon=":material/check_circle:",
                    color="green" if confidence >= 0.8 else "orange",
                )

            st.metric("Predicted species", f"Iris {predicted_label}")
            st.caption(SPECIES_DESCRIPTIONS.get(predicted_label, ""))

            prob_df = pd.DataFrame(
                {
                    "Species": [f"Iris {cls}" for cls in preprocess["classes"]],
                    "Probability": [float(p) for p in probs],
                }
            )
            prob_chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    y=alt.Y("Species:N", sort="-x", title=None),
                    color=alt.Color("Species:N", legend=None),
                    tooltip=[
                        alt.Tooltip("Species:N"),
                        alt.Tooltip("Probability:Q", format=".2%"),
                    ],
                )
                .properties(height=150)
            )
            st.altair_chart(prob_chart, width="stretch")

        with st.container(border=True):
            st.subheader("Position in petal feature space", anchor=False)
            base_points = (
                alt.Chart(df)
                .mark_circle(size=70, opacity=0.75)
                .encode(
                    x=alt.X("petal_length:Q", title="Petal length (cm)"),
                    y=alt.Y("petal_width:Q", title="Petal width (cm)"),
                    color=alt.Color("species:N", title="Species"),
                    tooltip=["species", "sepal_length", "sepal_width", "petal_length", "petal_width"],
                )
            )
            user_df = pd.DataFrame(
                [{"petal_length": petal_length, "petal_width": petal_width, "label": "Your input"}]
            )
            user_point = (
                alt.Chart(user_df)
                .mark_point(shape="diamond", size=220, filled=True, color="#1f2328", stroke="#ffffff", strokeWidth=1.5)
                .encode(
                    x="petal_length:Q",
                    y="petal_width:Q",
                    tooltip=[
                        alt.Tooltip("label:N", title="Sample"),
                        alt.Tooltip("petal_length:Q", title="Petal length"),
                        alt.Tooltip("petal_width:Q", title="Petal width"),
                    ],
                )
            )
            st.altair_chart((base_points + user_point).properties(height=280), width="stretch")

if perf_tab.open:
    with perf_tab:
        with st.container(horizontal=True):
            st.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}", border=True)
            st.metric("Test loss", f"{metrics['test_loss']:.4f}", border=True)
            st.metric("Training samples", metrics["train_samples"], border=True)
            st.metric("Test samples", metrics["test_samples"], border=True)

        chart_col1, chart_col2 = st.columns(2, gap="large")
        history = metrics["history"]
        epochs = list(range(1, len(history["accuracy"]) + 1))

        with chart_col1:
            with st.container(border=True):
                st.subheader("Accuracy across epochs", anchor=False)
                acc_df = pd.DataFrame(
                    {
                        "Epoch": epochs,
                        "Train accuracy": history["accuracy"],
                        "Validation accuracy": history["val_accuracy"],
                    }
                ).set_index("Epoch")
                st.line_chart(acc_df)

        with chart_col2:
            with st.container(border=True):
                st.subheader("Loss across epochs", anchor=False)
                loss_df = pd.DataFrame(
                    {
                        "Epoch": epochs,
                        "Train loss": history["loss"],
                        "Validation loss": history["val_loss"],
                    }
                ).set_index("Epoch")
                st.line_chart(loss_df)

        cm_col, report_col = st.columns([1, 1.4], gap="large")
        classes = metrics["classes"]

        with cm_col:
            with st.container(border=True):
                st.subheader("Test confusion matrix", anchor=False)
                cm = metrics["confusion_matrix"]
                cm_rows = [
                    {"Actual": classes[i], "Predicted": classes[j], "Count": cm[i][j]}
                    for i in range(len(classes))
                    for j in range(len(classes))
                ]
                cm_df = pd.DataFrame(cm_rows)
                heatmap = (
                    alt.Chart(cm_df)
                    .mark_rect()
                    .encode(
                        x=alt.X("Predicted:N"),
                        y=alt.Y("Actual:N"),
                        color=alt.Color("Count:Q", scale=alt.Scale(scheme="greens"), legend=None),
                        tooltip=["Actual", "Predicted", "Count"],
                    )
                )
                text = heatmap.mark_text(baseline="middle", fontSize=14).encode(
                    text="Count:Q",
                    color=alt.condition(
                        alt.datum.Count > 5, alt.value("white"), alt.value("#1f2328")
                    ),
                )
                st.altair_chart((heatmap + text).properties(height=260), width="stretch")

        with report_col:
            with st.container(border=True):
                st.subheader("Per-class classification metrics", anchor=False)
                report = metrics["classification_report"]
                report_rows = [
                    {
                        "Species": cls,
                        "Precision": report[cls]["precision"],
                        "Recall": report[cls]["recall"],
                        "F1 score": report[cls]["f1-score"],
                        "Support": int(report[cls]["support"]),
                    }
                    for cls in classes
                ]
                st.dataframe(
                    pd.DataFrame(report_rows),
                    hide_index=True,
                    column_config={
                        "Precision": st.column_config.NumberColumn(format="%.3f"),
                        "Recall": st.column_config.NumberColumn(format="%.3f"),
                        "F1 score": st.column_config.NumberColumn(format="%.3f"),
                    },
                )

if data_tab.open:
    with data_tab:
        species_options = sorted(df["species"].unique().tolist())
        selected_species = st.pills(
            "Filter by species",
            options=species_options,
            default=species_options,
            selection_mode="multi",
        )
        filtered_df = df[df["species"].isin(selected_species)] if selected_species else df.iloc[0:0]

        with st.container(horizontal=True):
            st.metric("Rows shown", len(filtered_df), border=True)
            st.metric(
                "Avg petal length",
                f"{filtered_df['petal_length'].mean():.2f} cm" if len(filtered_df) else "—",
                border=True,
            )
            st.metric(
                "Avg sepal length",
                f"{filtered_df['sepal_length'].mean():.2f} cm" if len(filtered_df) else "—",
                border=True,
            )

        feature_options = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        with st.container(border=True):
            st.subheader("Feature relationship", anchor=False)
            axis_col1, axis_col2 = st.columns(2)
            with axis_col1:
                x_feat = st.selectbox("X-axis feature", feature_options, index=0)
            with axis_col2:
                y_feat = st.selectbox("Y-axis feature", feature_options, index=2)

            scatter = (
                alt.Chart(filtered_df)
                .mark_circle(size=75, opacity=0.8)
                .encode(
                    x=alt.X(f"{x_feat}:Q", title=x_feat.replace("_", " ").title()),
                    y=alt.Y(f"{y_feat}:Q", title=y_feat.replace("_", " ").title()),
                    color=alt.Color("species:N", title="Species"),
                    tooltip=["species", *feature_options],
                )
                .properties(height=320)
            )
            st.altair_chart(scatter, width="stretch")

        st.dataframe(filtered_df, hide_index=True)

