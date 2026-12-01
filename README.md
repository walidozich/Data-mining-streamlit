# DataMine Studio

Interactive data-mining workbench built with Streamlit for the *Fouille de Données* module (USTHB, 2025-2026). Load any CSV or Weka ARFF file and run the full pipeline without writing code: preprocessing, clustering, classification and linear regression.

Setup and run instructions: see [SETUP.md](SETUP.md). The full written report is in [report.pdf](report.pdf).

## Features

| Tab | What it does |
|---|---|
| **Preprocessing** | CSV or ARFF import, then four sub-tabs: **Explore** (preview, descriptive statistics, data types), **Clean** (drop / mean / median / mode, disabled when nothing is missing; **keep N random rows** for large datasets, with a restore button), **Normalise** (Min-Max or Z-score; columns that look like class labels are left out by default), **Visualise** (boxplot, scatter, histogram, correlation heatmap) |
| **Clustering** | K-Means, K-Medoids, AGNES, DIANA, DBSCAN, DENCLUE; elbow curve with automatic knee detection, silhouette score, dendrogram, PCA projection, side-by-side comparison of all six |
| **Supervised Learning** | 9 classifiers ranked on one split, a detailed view per model (metrics, confusion matrix, model-specific diagnostics), and simple + multiple linear regression |

**Interface conventions:** solid red buttons run something (split, train, cluster, apply); plain buttons and toggles only change what is shown. Every change to the data is confirmed by a short notification, and the supervised target defaults to the last column. While an algorithm runs, a spinner shows the elapsed time; **Compare All** buttons open a progress panel listing each model as it finishes, with its training time.

### Classifiers

| Model | Implementation | Model-specific view |
|---|---|---|
| k-NN | hand-written (TP1) | metrics for k = 1..10, best k by precision; distances computed 500 test rows at a time so large datasets fit in memory |
| Gaussian / Multinomial Naive Bayes | scikit-learn (TP2/3) | the two variants side by side |
| C4.5 | hand-written (TP3) | gain ratio, pessimistic pruning, pruned vs unpruned, tree drawing |
| CART | scikit-learn (TP3) | `ccp_alpha` chosen by stratified CV (at most 20 candidates spread over the pruning path, folds in parallel), alpha curve, tree drawing |
| MLP | scikit-learn (TP5) | convergence, loss curve, probabilities, hyperparameter study |
| Logistic Regression, Decision Tree (unpruned), Random Forest | scikit-learn | feature importance (trees) |

### Linear regression (TP4)

Simple regression (least-squares formulas) and multiple regression (normal equations), both checked against scikit-learn; coefficient table with standard errors, t statistics and p-values; R², MAE, RMSE; predicted-vs-actual plots; classification view after splitting the target at the training median; Wilcoxon and McNemar paired tests.

## Architecture

```mermaid
flowchart LR
    subgraph UI["app.py (Streamlit UI)"]
        T1[Preprocessing tab]
        T2[Clustering tab]
        T3[Supervised tab]
        SS[(st.session_state)]
    end
    IO[dataio.py<br/>CSV and ARFF reader]
    CL[clustering.py<br/>DIANA, DENCLUE, elbow knee]
    CF[classifiers.py<br/>k-NN, C4.5, CART, MLP helpers]
    RG[regression.py<br/>simple and multiple regression]
    SK[scikit-learn / scikit-learn-extra / SciPy]

    T1 -- writes processed_df --> SS
    SS -- processed_df --> T2
    SS -- processed_df --> T3
    T1 --> IO
    T2 --> CL
    T3 --> CF
    T3 --> RG
    IO --> SK
    CL --> SK
    CF --> SK
    RG --> SK
```

The algorithm modules have no Streamlit dependency, so they are unit-tested directly; the UI is tested end to end with Streamlit's `AppTest`.

### Data flow and result invalidation

Every result is stored in `st.session_state` and re-rendered on each rerun. Any change to the working dataset discards every result computed from the old one, so a chart can never describe data that no longer exists.

```mermaid
flowchart TD
    U[Upload CSV / ARFF] --> SET[set_processed_df]
    D[Drop rows / Fill missing / Normalise] --> SET
    SET --> PD[processed_df updated]
    SET --> CLR[clear derived results:<br/>elbow, clusters, comparison,<br/>train/test split, models, regression]
    PD --> RUN[User re-runs an algorithm]
    RUN --> STORE[result stored in session_state]
    STORE --> RENDER[rendered on every rerun]
```

### Supervised tab flow

```mermaid
flowchart TD
    TGT[Choose target] --> CONT{numeric with<br/>more than 20 values?}
    CONT -- yes --> BIN[discretise into classes]
    CONT -- no --> SPLIT
    BIN --> SPLIT[Split Dataset<br/>rows with missing target dropped]
    SPLIT --> CMP[Compare All Models]
    SPLIT --> ONE[Train & Evaluate one model]
    ONE --> VIEW[metrics, confusion matrix,<br/>model-specific view]
    REG[Regression target + variable] --> FIT[Fit Regression<br/>own split]
    FIT --> REGV[metrics, equations, coefficients,<br/>plots, median classification]
```

## Project layout

```
app.py              Streamlit UI (three tabs)
dataio.py           CSV and ARFF reader
clustering.py       hand-written clustering algorithms
classifiers.py      hand-written / TP classifiers and helpers
regression.py       linear regression (TP4)
tests/              pytest suite (unit + AppTest end-to-end)
report.md / .pdf    written report
```

## Tests

```bash
python3 -m pytest -q
```
