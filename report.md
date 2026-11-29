# DataMine Studio | Project Report

**Module:** Fouille de Données (Data Mining)  
**Institution:** USTHB | Université des Sciences et de la Technologie Houari Boumediene  
**Academic Year:** 2025–2026  
**Author:** Cherchali Mohamed Walid  

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Technology Stack](#2-technology-stack)
3. [Architecture & Design Principles](#3-architecture--design-principles)
4. [Volet 1 | Preprocessing](#4-volet-1--preprocessing)
5. [Volet 2 | Clustering](#5-volet-2--clustering)
6. [Volet 3 | Supervised Learning](#6-volet-3--supervised-learning)
7. [Linear Regression](#7-linear-regression)
8. [Testing & Verification](#8-testing--verification)
9. [File Structure](#9-file-structure)

---

## 1. Project Overview

**DataMine Studio** is an interactive web application for data analysis built with Python and Streamlit. It was developed as the practical project for the *Fouille de Données* course and is structured around three main panels (*volets*), each representing a fundamental phase in the data mining pipeline:

| Volet | Purpose |
|-------|---------|
| Preprocessing | Import, explore, clean, normalise and visualise raw data |
| Clustering | Apply unsupervised learning algorithms to discover natural groupings |
| Supervised Learning | Train and evaluate 9 classification models, plus simple and multiple linear regression |

The application is designed to be **reusable** , any CSV dataset can be loaded and processed through all three stages without writing a single line of code. The interface is fully interactive: every parameter, algorithm choice, and visualisation is controlled through widgets.

---

## 2. Technology Stack

| Library | Version constraint | Role |
|---------|--------------------|------|
| **Streamlit** | latest | Web UI framework , renders the interface and manages widget state |
| **Pandas** | latest | DataFrame operations, data loading, manipulation |
| **NumPy** | latest | Numerical arrays, mathematical operations |
| **Matplotlib** | latest | Base charting engine for all plots |
| **Seaborn** | latest | High-level statistical chart wrappers (boxplot, heatmap, scatter) |
| **scikit-learn** | latest | Clustering (KMeans, DBSCAN, AgglomerativeClustering), preprocessing scalers, classifiers, metrics, PCA |
| **scikit-learn-extra** | latest | K-Medoids algorithm (not in standard sklearn) |
| **SciPy** | latest | Hierarchical linkage, dendrograms, C4.5 pessimistic error bound, regression t-tests, Wilcoxon / McNemar tests |
| **pytest** | latest (dev only) | Automated test suite (`requirements-dev.txt`) |

All dependencies are listed in `requirements.txt` and can be installed with:

```bash
pip install -r requirements.txt
```

---

## 3. Architecture & Design Principles

### 3.1 Modules

The user interface lives in `app.py`; the algorithms written by hand or ported from the TPs live in three modules with **no Streamlit dependency**, so each one can be tested directly:

| File | Content |
|------|---------|
| `app.py` | Streamlit interface: the three tabs, charts, session state |
| `clustering.py` | DIANA, DENCLUE, elbow knee detection |
| `classifiers.py` | k-NN (TP1), C4.5 (TP3), CART pruning (TP3), MLP helpers (TP5) |
| `regression.py` | Simple and multiple linear regression (TP4) |

### 3.2 Three-tab layout

```
App
├── Tab 1 | Preprocessing
├── Tab 2 | Clustering
└── Tab 3 | Supervised Learning
```

Each tab is rendered by its own function (`render_preprocessing`, `render_clustering`, `render_supervised`). Tabs share data through `st.session_state` | the global key-value store that Streamlit preserves between reruns.

**Why functions:** Streamlit renders all three tabs in one script run. An early `st.stop()` inside one tab (for example "not enough numeric columns for clustering") used to halt the entire script, leaving the next tab blank. Inside a function, the same situation is a simple `return`: that tab stops, the others still render.

### 3.3 Data flow

```
CSV file  →  st.session_state.df  (raw, never modified)
               ↓
          st.session_state.processed_df  (modified by preprocessing)
               ↓
          Clustering tab reads processed_df
          Supervised tab reads processed_df
```

The raw DataFrame (`df`) is stored separately from the processed version (`processed_df`) so the user can always see what the original data looked like.

### 3.4 Persistent results with session_state

A critical architectural decision: **every computed result is stored in `st.session_state` and rendered unconditionally**, not inside the `if button:` block that produces it.

**Why this matters:** Streamlit re-runs the entire script from top to bottom on every user interaction. If a chart is rendered inside `if st.button("Generate"):`, it only appears on the exact rerun triggered by that button click , any subsequent interaction (clicking a different button, changing a slider) causes a new rerun where the button returns `False`, making the chart disappear.

The pattern used throughout the application:

```python
# Compute and STORE when button is clicked
if st.button("Run"):
    result = compute_something()
    st.session_state.my_result = result   # ← persisted

# Always RENDER from state , survives every rerun
if st.session_state.my_result is not None:
    render(st.session_state.my_result)    # ← always visible
```

### 3.5 Invalidating results when the data changes

Stored results describe the data they were computed on. Every operation that replaces the working dataset (upload, drop rows, fill missing values, normalise) goes through a single function, `set_processed_df()`, which also clears every derived result: elbow curve, clustering labels, comparisons, train/test split, trained models and regression results. Without it, dropping rows after clustering left labels for 136 rows next to a dataset of 130 rows, and the next chart crashed.

---

## 4. Volet 1 | Preprocessing

### 4.1 Section 01 | Data Import

**What it does:** Loads a CSV file uploaded by the user.

**Why CSV:** CSV (Comma-Separated Values) is the most universal data format in data science. Virtually every data source , databases, Excel, web scraping , can export to CSV.

**Important implementation detail | file identity check:**

```python
_file_id = (uploaded_file.name, uploaded_file.size)
if _file_id != st.session_state._last_file_id:
    st.session_state.df = pd.read_csv(uploaded_file)
    st.session_state.processed_df = st.session_state.df.copy()
```

Streamlit's `st.file_uploader` widget keeps the uploaded file object alive across every rerun for as long as the file is loaded in the widget. Without the identity check, clicking any button would trigger a rerun, the file object would still be non-null, and `pd.read_csv` would re-read the original file , **resetting all cleaning and normalisation work silently**. By comparing `(name, size)` to the last seen file, we only re-read when the user uploads a genuinely new or different file.

When a new file is loaded, all downstream results (clustering labels, model results, visualisations) are cleared from `st.session_state` to avoid showing stale results from the previous dataset.

---

### 4.2 Section 02 | Exploration

**What it does:** Shows the first 8 rows of the dataset and two optional detail panels.

**Descriptive Statistics button** , calls `df.describe(include="all")` which computes:
- For numeric columns: count, mean, standard deviation, min, 25th percentile, median (50th), 75th percentile, max
- For categorical columns: count, unique value count, most frequent value (top), its frequency (freq)

**Why this is the first step:** Before doing anything with data, you need to understand its scale, distribution, and range. A column with values ranging from 0 to 1,000,000 behaves very differently from one ranging from 0 to 1. Descriptive statistics reveal this immediately.

**Data Types & Nulls button** | shows dtype, absolute null count, and null percentage per column.

**Why dtype matters:** Algorithms operate on numbers. A column containing numbers stored as strings (dtype `object`) will be ignored by clustering and will need encoding for classification. Seeing dtypes early prevents confusion later.

**Note on serialisation:** The raw `df.dtypes` Series contains numpy dtype objects (`numpy.dtypes.BoolDType`, etc.) which newer versions of PyArrow (used internally by Streamlit) cannot serialise. The fix was `.astype(str)` to convert all dtype objects to plain strings like `"float64"`, `"object"` before display.

---

### 4.3 Section 03 | Cleaning

Missing values (also called null values or NaN , Not a Number) are one of the most common data quality problems. Most machine learning algorithms cannot handle missing values directly and will either crash or produce incorrect results.

**Missing values counter:**
```python
missing_total = int(df.isnull().sum().sum())
```
This sums the null count across all columns, giving a single number for the whole dataset.

#### Drop rows with NaN

**What it does:** Removes every row that contains at least one missing value.

**When to use it:** When missing data is sparse (e.g. less than 5% of rows) and the dataset is large enough that losing those rows won't matter. Dropping is the simplest and safest option , no statistical assumptions are made.

**Why not always drop:** If 30% of rows have at least one NaN, dropping them means losing 30% of data, which can heavily bias the remaining dataset (the remaining rows may not be representative).

#### Fill Missing Values

**What it does:** Replaces NaN values with a computed substitute. Three strategies are offered:

| Strategy | Formula | When to use |
|----------|---------|-------------|
| **Mean** | Sum of values / count of values | Numeric columns with roughly symmetric distributions |
| **Median** | Middle value when sorted | Numeric columns with skewed distributions or outliers (the median is robust to extremes) |
| **Mode** | Most frequent value | Categorical (text) columns or discrete numeric columns |

**Why this is better than dropping in many cases:** Filling preserves all rows, keeping the dataset size intact and avoiding the introduction of selection bias.

**Implementation detail:** The code checks `dtype in [np.float64, np.int64]` to apply mean/median to numeric columns, and falls back to mode for all other types (strings, categories, booleans).

---

### 4.4 Section 04 , Normalisation

**Why normalisation is necessary:**

Many algorithms , especially distance-based ones like K-Means, K-Medoids, and DBSCAN , compute distances between data points. If one column has values in the range [0, 1,000,000] (e.g. salary) and another in [0, 1] (e.g. a rate), the salary column will completely dominate the distance calculation. The algorithm effectively ignores the second column. Normalisation brings all columns to a comparable scale.

**Logistic Regression** also converges much faster (fewer iterations) on normalised data because the gradient descent steps are more uniform across dimensions.

Two methods are offered:

#### Min-Max Scaling

$$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Transforms every value to the range **[0, 1]**. The shape of the distribution is preserved exactly. Sensitive to outliers , a single extreme value will compress all other values toward zero.

**Implementation:** `sklearn.preprocessing.MinMaxScaler`

**When to use:** When you know the data has no extreme outliers, or when the algorithm requires values in a bounded range.

#### Standardisation (Z-score normalisation)

$$x' = \frac{x - \mu}{\sigma}$$

Transforms values to have **mean = 0 and standard deviation = 1**. Does not bound values to a fixed range. More robust to outliers than Min-Max. The resulting values represent how many standard deviations each point is from the mean.

**Implementation:** `sklearn.preprocessing.StandardScaler`

**When to use:** When the data may contain outliers, or when the algorithm assumes normally distributed features (e.g. Logistic Regression, PCA).

The user selects which specific columns to normalise via a multiselect widget , this allows preserving the original scale of ID columns or already-normalised columns.

---

### 4.5 Section 05 , Visualisation

Four chart types are available, all restricted to **numeric columns** because statistical plots require numerical data.

#### Boxplot

Displays the five-number summary of a single column: minimum, Q1 (25th percentile), median, Q3 (75th percentile), maximum. Points beyond 1.5× the interquartile range (IQR) are shown as individual dots and are considered **outliers**.

**Why useful:** Immediately reveals outliers, the spread of the data, and whether the distribution is skewed. Essential before deciding on a cleaning strategy.

#### Scatter Plot

Plots two columns against each other as (x, y) points.

**Why useful:** Reveals correlations between variables. If points form a diagonal line, the columns are correlated. If they form a cloud, they are independent. Can reveal clusters visually before running any algorithm.

#### Histogram

Divides a column's values into bins and counts how many values fall in each bin. The KDE (Kernel Density Estimate) curve overlaid on the histogram shows the smooth probability distribution.

**Why useful:** Shows the shape of the distribution , is it bell-shaped (normal), skewed left or right, bimodal (two peaks)? This informs the choice of normalisation method and filling strategy.

#### Correlation Heatmap

Computes the Pearson correlation coefficient between every pair of numeric columns and displays the result as a colour-coded matrix. Values range from -1 (perfect negative correlation) to +1 (perfect positive correlation). Zero means no linear relationship.

**Why useful:** Identifies redundant features (highly correlated columns carry the same information) and potential predictive relationships before modelling.

**All visualisations persist** across interactions because their configuration (chart type, selected columns) is stored in `st.session_state.prep_viz` and re-rendered on every rerun.

---

## 5. Volet 2 , Clustering

Clustering is an **unsupervised learning** task: there are no labels, no target column. The goal is to discover natural groupings (clusters) in the data based purely on the similarity of data points.

The application implements **6 clustering algorithms**, covering the three main families: partitional, hierarchical, and density-based.

All clustering is performed on the **numeric columns only**, after dropping remaining NaN rows. A PCA projection to 2D is computed to visualise the results.

---

### 5.1 K-Means

**Family:** Partitional

**How it works:**
1. Randomly initialise k centroids (one per desired cluster)
2. Assign each point to the nearest centroid (Euclidean distance)
3. Recompute each centroid as the mean of its assigned points
4. Repeat steps 2–3 until assignments stop changing (convergence)

**Parameter:** `k` , the number of clusters (chosen by the user)

**Implementation:** `sklearn.cluster.KMeans` with `n_init="auto"` (runs the algorithm multiple times with different starting centroids and keeps the best result, avoiding bad random initialisations).

**Strengths:** Fast, scales well to large datasets, easy to understand.

**Weaknesses:** Must specify k in advance. Sensitive to outliers (centroids are means, so one extreme point can pull a centroid far from the actual cluster). Assumes clusters are spherical and roughly equal in size.

---

### 5.2 K-Medoids

**Family:** Partitional

**How it works:** Identical to K-Means, except the cluster "centre" must be an **actual data point** (the medoid , the point that minimises the sum of distances to all other points in the cluster), not an abstract mean coordinate.

**Parameter:** `k`

**Implementation:** `sklearn_extra.cluster.KMedoids`

**Why it exists:** In K-Means, the centroid is a computed average that may not correspond to any real data point. This is mathematically convenient but can be meaningless in some domains (e.g. if your data represents customers, the average customer may not be a real customer). K-Medoids always picks a real data point as the representative, making results more interpretable.

**Strengths:** More robust to outliers than K-Means (the medoid is chosen to minimise total distance, so a single extreme point can only become a cluster representative if it genuinely represents the cluster).

**Weaknesses:** Slower than K-Means (O(n²) complexity), still requires k to be specified.

---

### 5.3 AGNES (Agglomerative Nesting)

**Family:** Hierarchical , bottom-up

**How it works:**
1. Start with every point in its own cluster (n clusters)
2. Find the two closest clusters and merge them into one
3. Repeat step 2 until the desired number of clusters k remains

The "closeness" between clusters depends on the **linkage method**:

| Linkage | Distance between clusters A and B |
|---------|----------------------------------|
| **Ward** | Minimises the increase in total within-cluster variance after merging |
| **Complete** | Maximum distance between any point in A and any point in B |
| **Average** | Average distance between all pairs (one from A, one from B) |
| **Single** | Minimum distance between any point in A and any point in B |

**Implementation:** `sklearn.cluster.AgglomerativeClustering`

**Why it's useful:** Produces a hierarchy , you can cut the dendrogram at any level to get any number of clusters without re-running the algorithm. Ward linkage tends to produce compact, evenly sized clusters similar to K-Means but without the centroid assumption.

**Dendrogram:** For AGNES, the application can display a dendrogram (hierarchical tree diagram) computed via `scipy.cluster.hierarchy.linkage`. The dendrogram shows the full merging history , the height of each merge indicates how dissimilar the merged clusters were. This helps choose k visually: look for the tallest horizontal cut that separates the tree into the desired number of branches.

---

### 5.4 DIANA (Divisive Analysis)

**Family:** Hierarchical , top-down

**How it works (Kaufman & Rousseeuw, 1990):**
1. Start with all points in one single cluster
2. Choose the cluster with the largest **diameter** (maximum pairwise distance between two of its points)
3. Inside it, the point with the highest **average dissimilarity** to the others starts a **splinter group**
4. For every remaining point compute `gain = (average distance to the rest) - (average distance to the splinter group)`; move the point with the largest positive gain to the splinter group, and repeat until no gain is positive
5. The splinter group and the rest become two clusters; repeat from step 2 until k clusters exist

**Parameter:** `k`

**Implementation:** Custom , implemented from scratch in `diana_clustering()` because DIANA is not available in any standard Python library.

```python
splinter[argmax(avg_dissimilarity)] = True          # seed the splinter group
while rest has more than one point:
    gain = avg_dist_to_rest - avg_dist_to_splinter  # for each remaining point
    if gain.max() <= 0:
        break
    splinter[argmax(gain)] = True                   # move the best point
```

**Correction made during the project:** an earlier version split the chosen cluster with K-Means (k=2). That is *bisecting K-Means*, not DIANA, and it depends on row order. The current version follows the splinter-group procedure; a hand-worked test on `[0, 5, 6, 10, 12, 17]` checks it: 17 seeds the splinter group (average dissimilarity 10.4), 12 then 10 join it (gains +1.75 and +1.83), giving `{0, 5, 6} | {10, 12, 17}`, whereas bisecting K-Means isolated 0.

**Why DIANA is the dual of AGNES:** AGNES builds the hierarchy upward (merge), DIANA builds it downward (split). Theoretically, DIANA makes globally better initial splits because it considers the entire dataset when deciding what to divide, whereas AGNES can make locally good but globally suboptimal merges.

**Trade-off:** DIANA is computationally more expensive than AGNES because it evaluates the diameter of every cluster at every step.

---

### 5.5 DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

**Family:** Density-based

**How it works:**
1. For each point, count how many other points are within distance `ε` (epsilon)
2. A point is a **core point** if it has at least `min_samples` neighbours within ε
3. Core points that are reachable from each other (within ε of each other) form a cluster
4. Non-core points that are reachable from a core point are **border points** (assigned to that cluster)
5. Points that are not reachable from any core point are **noise** (label = -1)

**Parameters:**
- `ε (eps)` , the neighbourhood radius. Smaller values → more noise, more clusters. Larger values → fewer clusters, more points merged together
- `min_samples` , minimum number of points to form a dense region (core point threshold)

**Implementation:** `sklearn.cluster.DBSCAN`

**Why DBSCAN is fundamentally different from K-Means:**
- Does **not** require specifying k in advance , the number of clusters is determined by the data
- Can find clusters of **arbitrary shape** (not just spherical), including elongated or ring-shaped clusters
- Explicitly identifies **noise points** (outliers) rather than forcing every point into a cluster
- Fails in datasets with widely varying density , a single ε cannot simultaneously capture dense and sparse regions

**Application note:** Noise points are displayed in grey in the PCA visualisation and counted separately in the metrics panel.

---

### 5.6 DENCLUE (DENsity CLUstEring)

**Family:** Density-based (kernel density estimation)

**How it works:**
1. Model the overall data density as a sum of Gaussian kernels centred at each data point:
   $$f(x) = \frac{1}{n} \sum_{i=1}^{n} e^{-\frac{\|x - x_i\|^2}{2\sigma^2}}$$
2. For each data point, perform **gradient ascent** (mean-shift) on this density function , iteratively move toward the direction of steepest density increase until convergence:
   $$x^{(t+1)} = \frac{\sum_i x_i \cdot e^{-\frac{\|x^{(t)} - x_i\|^2}{2\sigma^2}}}{\sum_i e^{-\frac{\|x^{(t)} - x_i\|^2}{2\sigma^2}}}$$
3. Each point converges to a **density attractor** (a local density maximum)
4. Points that converge to the same attractor (within distance `0.6σ` of each other) belong to the same cluster

**Parameters:**
- `σ (sigma)` , the bandwidth of the Gaussian kernel. Controls the smoothness of the density estimate. Small σ → many narrow peaks (many clusters). Large σ → few broad peaks (few clusters)
- Convergence tolerance , stops gradient ascent when the step size falls below this threshold

**Implementation:** Custom , implemented from scratch in `denclue_clustering()` because no standard Python library provides DENCLUE. The implementation uses vectorised NumPy operations for efficiency.

**Why DENCLUE is theoretically elegant:** Unlike DBSCAN which uses a hard threshold (point is in or out of ε-neighbourhood), DENCLUE uses a smooth kernel function. Every point influences every other point, with influence decreasing exponentially with distance. This makes it more statistically principled and naturally handles varying densities.

**Practical limitation:** The gradient ascent for every point requires O(n²) distance computations, making it slow on datasets larger than a few thousand rows.

---

### 5.7 The Elbow Curve

**What it is:** A heuristic for choosing k in k-based algorithms.

**How it works:** Run K-Means for k = 1, 2, ..., max_k and record the **inertia** (sum of squared distances from each point to its cluster centroid) for each k. Plot inertia vs k.

**What to look for:** As k increases, inertia always decreases (more clusters = points closer to their centroid). But the decrease gets smaller and smaller. The "elbow" , the point where the curve bends most sharply , is the optimal k. After this point, adding more clusters gives diminishing returns.

**Automatic knee detection:** the curve is computed as soon as the Clustering tab opens. The suggested k is the point of the curve farthest (perpendicular distance) from the straight line joining its first and last points. It becomes the default value of every k slider, and is shown on the chart.

**Implementation note:** Results are stored in `st.session_state` and recomputed only when the data changes.

---

### 5.8 Clustering Evaluation , Silhouette Score

**What it is:** A metric that quantifies how well-separated the clusters are, without requiring any ground truth labels.

**Formula:** For each point i:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Where:
- `a(i)` = mean distance from point i to all other points in the **same** cluster (cohesion)
- `b(i)` = mean distance from point i to all points in the **nearest other** cluster (separation)

The silhouette score is the mean s(i) over all points.

**Interpretation:**
- Close to **+1**: dense, well-separated clusters
- Close to **0**: overlapping clusters
- Close to **-1**: points may be assigned to the wrong cluster

**Implementation:** `sklearn.metrics.silhouette_score`. For DBSCAN and DENCLUE, noise points (label = -1) are excluded from the computation since they do not belong to any cluster.

---

### 5.9 PCA Visualisation

**Problem:** Clustering is performed in the full feature space (which may have dozens of dimensions). Humans can only perceive 2D or 3D visualisations.

**Solution:** Principal Component Analysis (PCA) , a dimensionality reduction technique that finds the two directions in the high-dimensional space that capture the most variance, and projects all points onto these two directions.

**Why PCA:** PCA preserves as much of the original structure as possible in the reduced space. Points that were far apart in the original space tend to be far apart in the 2D projection, and points that were close tend to remain close. The resulting scatter plot gives a faithful (though compressed) view of the cluster structure.

**Implementation:** `sklearn.decomposition.PCA(n_components=2).fit_transform(X_clust)`

---

## 6. Volet 3 , Supervised Learning

Supervised learning differs from clustering in one fundamental way: **the target variable is known**. Each row in the dataset has a label (a class), and the goal is to train a model that can predict the class of new, unseen rows.

---

### 6.1 Target Column Detection & Continuous Target Handling

Before splitting, the application analyses the selected target column:

- **Text or few distinct values** (string labels, integer classes) → proceed directly
- **Numeric with more than 20 distinct values**, or detected as continuous by `sklearn.utils.multiclass.type_of_target()` → treated as continuous and discretised

**Why the 20-value rule:** `type_of_target` calls a float column whose values are all whole numbers (151.0, 75.0, ...) "multiclass". On the Diabetes dataset this silently produced 214 classes of one or two rows each, and every model scored 0 % accuracy. Counting distinct values catches these columns.

**Why this check matters:** A continuous column fed to a classifier produces the error `ValueError: Unknown label type: continuous`. The application detects this before the split and offers an automatic discretisation panel.

#### Discretisation (Binning)

The continuous variable is divided into `n` discrete bins, converting it into a classification target:

| Strategy | Method | Best for |
|----------|--------|---------|
| **Quantile (equal frequency)** | `pd.qcut` , each bin contains the same number of points | Skewed distributions , avoids empty bins |
| **Equal width** | `pd.cut` , each bin covers the same value range | Uniform distributions |

Label styles:
- **Text** , ordered names chosen for the number of bins: `Low / High` (2), `Low / Medium / High` (3), `Low / Medium / High / Very High` (4), `Very Low … Very High` (5), `Level 1 … Level n` beyond
- **Numeric** , `0`, `1`, `2`, ... (any number of bins)

**Example:** A `popularity` column with 9,409 unique float values can become a 3-class target: `Low` (0–33rd percentile), `Medium` (33rd–67th), `High` (67th–100th).

---

### 6.2 Train / Test Split

**Why split the data:** A model trained and evaluated on the same data will appear to perform perfectly but will fail completely on new data , this is called **overfitting**. By reserving a portion of the data (the test set) that the model never sees during training, we get an honest estimate of real-world performance.

**Implementation:** `sklearn.model_selection.train_test_split` with `stratify=y` when possible.

**Stratified splitting:** When `stratify=y` is used, the class proportions in the train and test sets are the same as in the full dataset. For example, if 30% of the data belongs to class A, both the train set and test set will also have ~30% class A. This is important for imbalanced datasets , without stratification, the test set might accidentally contain no examples of a rare class.

**Stratification condition:** Applied only when every class has at least 2 examples (required by the stratification algorithm).

The user controls the test set percentage (10%–50%) via a slider. The default is 80%/20% train/test split.

**Missing values:** rows whose target is missing are ignored (they cannot be learnt from) and the number of ignored rows is shown. Missing values in the feature columns stop the split with a message pointing to the Cleaning section, rather than crashing inside a model.

After splitting, the application displays three persistent metrics: number of training samples, number of test samples, and number of features.

---

### 6.3 Feature Encoding | `pd.get_dummies`

Before training, all feature columns (everything except the target) pass through `pd.get_dummies()`. This converts categorical (text) columns into binary (0/1) columns , one per unique value. This is called **one-hot encoding**.

**Why it's needed:** Machine learning algorithms operate on numbers. A column with values `["Action", "Drama", "Comedy"]` must become three binary columns:
- `genre_Action`: 1 if Action, 0 otherwise
- `genre_Drama`: 1 if Drama, 0 otherwise
- `genre_Comedy`: 1 if Comedy, 0 otherwise

**Warning:** If a column has thousands of unique values (e.g. actor names, movie titles), `get_dummies` creates thousands of near-empty binary columns. This is called the **curse of dimensionality** and severely hurts model performance. Such columns should be dropped before splitting.

---

### 6.4 Model Comparison

The "Compare All Models" button trains all nine classifiers on the same train/test split and ranks them by F1-Score descending. A model that cannot be applied to the data (Multinomial NB with negative features) is skipped with an explanation instead of failing the whole comparison.

Results are displayed as:
1. A ranked table with 🥇🥈🥉 medals and all four metrics as percentages
2. A grouped bar chart for visual comparison

---

### 6.5 Classifier 1 | Logistic Regression

Despite the name, Logistic Regression is a **classification** algorithm, not regression. It models the probability that a data point belongs to each class.

**How it works:** Fits a logistic (sigmoid) function to the feature values to output class probabilities:
$$P(y=1|x) = \frac{1}{1 + e^{-(w \cdot x + b)}}$$

The decision boundary is a **hyperplane** in feature space (linear boundary).

**Solver selection (automatic):**
- **2 classes (binary):** `solver='liblinear'` , very fast for binary problems
- **3+ classes (multiclass):** `solver='lbfgs'` , supports multiclass natively via a multinomial formulation

This automatic selection was added after encountering `ValueError: The 'liblinear' solver does not support multiclass classification` when users discretised continuous targets into 3+ bins.

**Strengths:** Fast, interpretable (coefficients show feature importance), gives calibrated probabilities.  
**Weaknesses:** Assumes a linear decision boundary , cannot capture complex non-linear relationships.

---

### 6.6 Classifier 2 | Decision Tree (unpruned)

**How it works:** Builds a tree of yes/no questions about feature values. Each internal node asks a question (e.g. `budget > 50,000,000?`), each branch is an answer, and each leaf is a predicted class. The tree is built greedily , at each step, it picks the split that maximises information gain (reduces entropy / impurity the most).

**Implementation:** `sklearn.tree.DecisionTreeClassifier` with default settings, i.e. a fully grown Gini tree. It is labelled *unpruned* in the interface to distinguish it from CART (section 6.11), which is the same tree pruned by cost complexity.

**Strengths:** Completely interpretable , the tree can be visualised and explained in plain language. No feature scaling required. Handles non-linear relationships.  
**Weaknesses:** Prone to **overfitting** , a deep tree will memorise the training data and fail on new data. Single trees can be unstable (small changes in data lead to very different trees).

---

### 6.7 Classifier 3 | Random Forest

**How it works:** An **ensemble** method that builds hundreds of decision trees, each trained on a random subset of the training rows (bootstrap sampling) and using a random subset of features at each split. The final prediction is the **majority vote** across all trees.

**Implementation:** `sklearn.ensemble.RandomForestClassifier`

**Why it's better than a single Decision Tree:** The randomness and averaging cancel out the overfitting of individual trees. Each tree sees different data and different features, so they make different errors , errors that average out across the ensemble.

**Strengths:** Highly accurate, robust to overfitting, handles high-dimensional data well, provides feature importance scores.  
**Weaknesses:** Slower and less interpretable than a single Decision Tree. Cannot extrapolate beyond the range of training data.

---

### 6.8 Classifier 4 | k-NN (TP1, hand-written)

**How it works:** a test point receives the majority class among its `k` nearest training points (Euclidean distance). On a tie, the class of the nearest neighbour among the tied classes wins.

**Implementation:** `KNNClassifier` in `classifiers.py`, ported from TP1:
- z-score normalisation whose mean and standard deviation are learnt **on the training set only**, then applied to the test set (no information leaks from the test set)
- distances computed as `|a|² + |b|² - 2a·b` instead of building the full difference tensor, so memory stays proportional to `n_test × n_train`

**Choice of k:** k = 1..10 are all evaluated; the chosen k has the highest precision (smallest k on ties), as in TP1. The detailed view shows the four metrics for every k. As in the TP, k is chosen on the test set, which makes the reported score slightly optimistic.

**Verification:** on the Pima diabetes split of TP1, the port and the notebook give identical predictions for every k (distances agree to 1.8e-14).

---

### 6.9 Classifiers 5-6 | Gaussian and Multinomial Naive Bayes (TP2/3)

**How it works:** Bayes' rule with the "naive" assumption that features are independent given the class.
- **GaussianNB** models each feature as a normal distribution per class
- **MultinomialNB** models counts / frequencies and therefore requires **non-negative** features

**Implementation:** `sklearn.naive_bayes`. Selecting either shows both side by side on the same split (TP section 6). If a feature is negative (for example after Standardization), Multinomial NB is not applied: the interface explains why and suggests Min-Max scaling.

**Verification:** with the TP split (20 %, `random_state=42`, stratified) on Pima diabetes, the application reproduces the TP accuracies: 0.708 (Gaussian) and 0.565 (Multinomial).

---

### 6.10 Classifier 7 | C4.5 (TP3, hand-written)

**How it works (Quinlan):**
- **Split criterion:** gain ratio = information gain / split information, compared only among candidate splits whose gain is at least the average gain (avoids favouring splits with tiny split information)
- **Numeric attributes:** binary split at the midpoint of two consecutive values
- **Categorical attributes:** one branch per value; an unseen value at prediction time falls back to the node's majority class
- **Pessimistic pruning:** bottom-up, a subtree is replaced by a leaf when the leaf's estimated errors are not worse. Estimated errors use the Clopper-Pearson upper bound with confidence factor 0.25: `N × Beta⁻¹(1 - CF; E + 1, N - E)`

**Implementation:** `C45Classifier` in `classifiers.py`. Categorical columns are given to C4.5 *before* one-hot encoding, so it keeps its multi-way branches. The threshold search sorts each column once and uses cumulative class counts instead of filtering the data for every candidate threshold.

**Detailed view:** pruned vs unpruned (leaves, depth, train and test accuracy) and the drawing of the pruned tree; trees with more than 30 leaves are shown as text rules.

**Verification:** compared with the TP3 notebook's own `ArbreC45`, the port builds identical trees with identical predictions, pruned and unpruned, on the TP iris file (4 leaves, depth 3) and on Pima diabetes (66 leaves after pruning), about 40 times faster (0.15 s vs 6.2 s).

---

### 6.11 Classifier 8 | CART (TP3)

**How it works:** a binary tree split on the **Gini index**, then simplified by **cost-complexity pruning**: each subtree's cost is its error plus `α × (number of leaves)`; larger α gives smaller trees.

**Choice of α:** candidate values come from `cost_complexity_pruning_path` on the training set; each is scored by stratified 6-fold cross-validation **on the training set only**; the best mean accuracy wins, and on ties the largest α (simplest tree). If a class has fewer than 6 training rows the number of folds is reduced accordingly.

**Detailed view:** chosen α, unpruned vs pruned statistics, CV accuracy per α, and the drawing of the pruned tree (`plot_tree`).

**Verification:** same α, same tree and same predictions as the TP3 cells on the TP iris file (α = 0.0256, 3 leaves) and on Pima diabetes (α = 0.0076, 6 leaves). In the application on Pima diabetes, pruning reduced the tree from 115 leaves to 4, at the cost of a few points of test accuracy.

---

### 6.12 Classifier 9 | MLP, Multilayer Perceptron (TP5)

**How it works:** a feed-forward neural network: input layer → hidden layers of 16 then 8 ReLU neurons → output layer (one sigmoid neuron for two classes, softmax otherwise), trained by back-propagation on the cross-entropy loss.

**Implementation:** a scikit-learn pipeline `StandardScaler → MLPClassifier((16, 8), relu, max_iter=1800)`. Because the scaler is inside the pipeline, it only learns from the data the pipeline is fitted on.

**Detailed view:** layer sizes, iterations used, final loss, whether training converged (the convergence warning is captured), the loss curve, and predicted probabilities for the first test rows.

**Hyperparameter study (on demand):** one parameter varied at a time, 18 configurations in total (architecture, activation, regularisation α, learning rate), each scored by stratified 7-fold CV on the training set and then on the test set. A progress bar shows the configuration being trained, since the study takes up to about a minute.

**Verification:** on the TP5 Breast Cancer split (`random_state=2026`, 28 % test), the application reproduces the TP: convergence in 357 / 1800 iterations, final loss 0.024, accuracy 0.969, precision 0.966, recall 0.950, F1 0.958.

---

### 6.13 Evaluation Metrics

All metrics use `average='weighted'` for multiclass problems , each class's metric is weighted by its proportion in the test set.

#### Accuracy

$$\text{Accuracy} = \frac{\text{Correct predictions}}{\text{Total predictions}}$$

The simplest metric. **Misleading on imbalanced datasets** , a model that always predicts the majority class can achieve high accuracy while being completely useless.

#### Precision

$$\text{Precision} = \frac{TP}{TP + FP}$$

Of all the times the model said "class X", what fraction were actually class X? High precision means few false alarms.

#### Recall

$$\text{Recall} = \frac{TP}{TP + FN}$$

Of all the actual class X examples, what fraction did the model correctly identify? High recall means few missed cases.

#### F1-Score

$$\text{F1} = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

The harmonic mean of Precision and Recall. A single balanced metric that accounts for both false positives and false negatives. **This is the primary ranking metric** in the model comparison table.

---

### 6.14 Confusion Matrix

A table showing exactly what the model predicted vs. what the true label was, for every combination of classes.

- **Diagonal cells** (top-left to bottom-right): correct predictions
- **Off-diagonal cells**: errors , row is the true class, column is the predicted class

**Why it matters:** Accuracy hides the pattern of errors. A confusion matrix shows *which* classes are being confused with each other, which is often the most actionable information for improving a model.

Displayed as a heatmap using Seaborn with the `Reds` colormap , darker red means more predictions in that cell.

---

### 6.15 Feature Importance

Available for the scikit-learn trees (**Decision Tree**, **Random Forest**, **CART**) (Logistic Regression uses coefficient magnitudes instead, which is not displayed here).

**What it measures:** Each feature's importance is proportional to how much it reduced impurity across all the splits that used that feature, averaged over all trees (for Random Forest).

Displayed as a horizontal bar chart of the top 20 features, sorted by importance descending.

**Why it's useful:** Reveals which input columns actually drive the predictions. Features with near-zero importance are useless and could be dropped to simplify the model and speed up training.

---

## 7. Linear Regression

Linear regression predicts a **continuous** target, so it has its own section at the bottom of the Supervised tab, with its own target, its own train/test split and its own metrics. It does not need the classification split.

### 7.1 Simple linear regression

One explanatory variable `X` and the line `Y = aX + b`, fitted by least squares:

$$a = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2}, \qquad b = \bar y - a \bar x$$

The variable defaults to the one most correlated with the target. The coefficients are computed with these formulas and checked against `LinearRegression` (the gap is displayed, around 1e-14). The Pearson correlation and its p-value are shown.

### 7.2 Multiple linear regression

All numeric columns are used: `Y = b₀ + b₁X₁ + … + bₙXₙ`, solved with the **normal equations** `(XᵀX) b = Xᵀy` and again checked against scikit-learn.

For each coefficient the table gives its value, the **standardized coefficient** (same model on centred-reduced variables, so effects are comparable), the standard error `√(s² · [(XᵀX)⁻¹]ⱼⱼ)`, the t statistic and the two-sided p-value (Student distribution with `N - p` degrees of freedom). Coefficients are sorted by absolute standardized value and those with p < 0.05 are marked significant.

If two columns are perfectly collinear, or there are fewer rows than coefficients, the normal equations have no unique solution: the application explains this instead of returning meaningless numbers.

### 7.3 Evaluation

- **R²** = 1 - Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)² , share of variance explained (1 perfect, 0 = predicting the mean)
- **MAE** and **RMSE** , average error in the target's own unit; RMSE penalises large errors more

Both models are reported on the training and the test set, with predicted-vs-actual plots.

**Classification view:** as in TP4, the target is split at the **training median** (class 1 = above it) and the same threshold is applied to predictions, giving accuracy, precision, recall, F1 and a confusion matrix for each model. The two models are compared on the same test rows with a Wilcoxon test on absolute errors and an exact McNemar test on the classes.

**Verification:** with the TP4 split (Diabetes dataset, `random_state=1957`, 27 % test) the application reproduces the TP conclusion: `progression = 10.38 × bmi - 119.38`, test R² = 0.374, RMSE = 60.5.

---

## 8. Testing & Verification

The project has an automated test suite (`python3 -m pytest -q`, 82 tests):

| Kind | What is checked |
|------|-----------------|
| **Unit tests** | each hand-written algorithm against hand-computed examples: Euclidean distances and k-NN ties, entropy, gain ratio and the pessimistic error bound for C4.5, the DIANA splinter procedure, least-squares coefficients and standard errors |
| **Reproduction tests** | published TP results reproduced exactly (TP4 regression coefficients and metrics) |
| **End-to-end tests** | Streamlit's `AppTest` runs the whole application: each algorithm from button click to displayed metrics, and the bugs found during the project (continuous targets, missing values, stale results after a data change, tab isolation) |

Each TP port was also compared with the original notebook code on the TP datasets (sections 6.8 to 6.12 and 7.3).

---

## 9. File Structure

```
Projet/
├── app.py                    # Streamlit interface (three tabs)
├── clustering.py             # DIANA, DENCLUE, elbow knee detection
├── classifiers.py            # k-NN, C4.5, CART, MLP (TP ports)
├── regression.py             # Simple and multiple linear regression (TP4)
├── tests/                    # pytest suite (unit + end-to-end)
├── requirements.txt          # Python dependencies
├── requirements-dev.txt      # Test dependency (pytest)
├── .streamlit/
│   └── config.toml           # Streamlit theme configuration
├── README.md / SETUP.md      # Overview and setup guide
├── report.md / report.pdf    # This report
└── .gitignore                # Git exclusion rules
```

### Running the application

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the app
streamlit run app.py
```

The application opens automatically in the browser at `http://localhost:8501`.

---

*Report generated for the Fouille de Données practical project | USTHB 2025–2026.*
