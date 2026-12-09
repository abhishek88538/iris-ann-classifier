# Iris species ANN classifier

A TensorFlow/Keras Artificial Neural Network (ANN) web application for classifying Iris flower species (`setosa`, `versicolor`, `virginica`) from sepal and petal measurements.

## Project structure

- `ANN Project.ipynb` — Original exploratory and training notebook.
- `train.py` — Reproducible training script that exports the Keras model, scaler parameters, and evaluation metrics.
- `streamlit_app.py` — Interactive Streamlit web app for live species prediction, model performance inspection, and dataset exploration.
- `data/Iris_dataset_classification.csv` — Iris dataset (150 samples, 4 features, 3 classes).
- `artifacts/` — Saved `iris_ann.keras` model, `preprocess.json`, and `metrics.json`.
- `.streamlit/config.toml` — Streamlit light theme configuration.
- `run_local.bat` — Windows launcher using Anaconda's Python environment.
- `requirements.txt` — Python dependencies for local and Streamlit Community Cloud deployment.

## Model architecture

- Input: 4 standardized features (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`)
- Hidden layer 1: Dense (16 units, ReLU)
- Hidden layer 2: Dense (8 units, ReLU)
- Output layer: Dense (3 units, Softmax)
- Optimizer & loss: Adam, categorical cross-entropy (100 epochs, batch size 8, 20% stratified test split)

## Run locally

### Windows (using `run_local.bat`)

```bat
cd /d "C:\Users\abhis\OneDrive\Desktop\Iris deep project ann"
run_local.bat
```

### From a fresh clone

```bash
git clone https://github.com/abhishek88538/iris-ann-classifier.git
cd iris-ann-classifier
pip install -r requirements.txt
streamlit run streamlit_app.py
```

To retrain the model and regenerate `artifacts/`:

```bash
python train.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and select **Create app**.
3. Choose this repository, branch `main`, and set the main file path to `streamlit_app.py`.
4. Click **Deploy**.

