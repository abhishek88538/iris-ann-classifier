# Iris ANN Classifier (Web App & REST API)

A TensorFlow/Keras Artificial Neural Network (ANN) web application for classifying Iris flower species (`setosa`, `versicolor`, `virginica`) from sepal and petal measurements (`4 -> 16 -> 8 -> 3`).

## Features

- **Dark Glassmorphism Web UI (`app.py`)**: Interactive measurement sliders, numeric inputs, sample presets, live confidence bar, probability breakdown bars, and prediction history log.
- **REST API Endpoints**:
  - `POST /predict` — JSON prediction and per-species probability breakdown.
  - `GET /api/stats` — Model architecture and evaluation metrics summary (`96.67%` test accuracy).
- **Optional Streamlit Dashboard (`streamlit_app.py`)**: Multi-tab Streamlit interface with training curves, confusion matrix heatmap, and dataset explorer.

## Project structure

- `ANN Project.ipynb` — Original exploratory and training notebook.
- `train.py` — Reproducible training script exporting `artifacts/iris_ann.keras`, `artifacts/ann_weights.npz`, `artifacts/preprocess.json`, and `artifacts/metrics.json`.
- `app.py` — Flask web server (`http://127.0.0.1:5000`).
- `templates/index.html`, `static/style.css`, `static/app.js` — Frontend UI assets.
- `streamlit_app.py` — Streamlit web app entry point.
- `data/Iris_dataset_classification.csv` — Iris dataset (150 samples, 4 features, 3 classes).
- `run_local.bat` — Windows launcher script.

## Run the Flask web app (`http://127.0.0.1:5000`)

```bash
git clone https://github.com/abhishek88538/iris-ann-classifier.git
cd iris-ann-classifier
pip install -r requirements.txt
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

*(On your local Windows machine, `python app.py` works directly from Command Prompt inside this project folder.)*

## Run the Streamlit app (optional)

```bash
streamlit run streamlit_app.py
```
