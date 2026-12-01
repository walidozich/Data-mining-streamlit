# Setup

How to run DataMine Studio on a fresh machine. It runs natively (no Docker) and needs no database, accounts, API keys or environment variables.

## Prerequisites

- **Python 3.10 or newer** (developed and tested on Python 3.14)
- `pip`
- A web browser

## 1. Get the code

```bash
git clone https://github.com/walidozich/Data-mining-streamlit.git
cd Data-mining-streamlit
```

(Or unzip the submission archive and `cd` into the extracted folder.)

## 2. Install dependencies

Optionally create a virtual environment first:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Then install:

```bash
pip install -r requirements.txt
```

`scikit-learn-extra` provides K-Medoids. If it fails to install on your platform the app still runs; only K-Medoids is unavailable (it is shown as "unavailable" in the comparison and explains why when selected).

## 3. Start the app

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>. Upload a CSV or ARFF file in the **Preprocessing** tab to begin.

## 4. Run the tests

```bash
pip install -r requirements-dev.txt
python3 -m pytest -q
```

The suite includes end-to-end tests that drive the whole app and takes about a minute.

## Example datasets

Any CSV works, and so does a Weka `.arff` file (numeric, nominal and date attributes; `?` is read as missing). Datasets used during development:

| Dataset | Good for |
|---|---|
| Iris (`sklearn.datasets.load_iris`) | clustering, multi-class classification, C4.5 / CART trees |
| Pima diabetes (`Outcome` target) | binary classification, k-NN, Naive Bayes |
| Diabetes (`sklearn.datasets.load_diabetes(scaled=False)`) | linear regression |
| Breast Cancer Wisconsin | MLP |

To export one from scikit-learn:

```bash
python3 -c "from sklearn.datasets import load_iris; load_iris(as_frame=True).frame.to_csv('iris.csv', index=False)"
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` on start | run `pip install -r requirements.txt` in the same Python environment as `streamlit` |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| "Feature columns contain missing values" | use **Preprocessing → Cleaning** before splitting |
| Algorithm very slow, browser tab freezes or the app stops on a large file (e.g. MNIST, 70 000 rows) | **Preprocessing → Clean → Keep random rows** (10 000 suggested) before running anything; K-Medoids, AGNES and DIANA need an n × n distance matrix (39 GB at 70 000 rows) |
| "Every point ended up in its own cluster" (DENCLUE, DBSCAN) | σ or ε is too small for the scale of the data: increase it, or normalise in **Preprocessing → Normalise** first (raw MNIST pixels go from 0 to 255) |
| "ARFF string attributes are not supported" | convert them with Weka's `StringToNominal` filter, or remove them |
| Multinomial NB skipped | it needs non-negative features; use Min-Max scaling instead of Standardization |
