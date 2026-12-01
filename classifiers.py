"""Hand-written classifiers ported from the TP notebooks (no Streamlit dependency)."""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class NotApplicableError(ValueError):
    """The algorithm cannot be applied to this data (e.g. negative values for MultinomialNB)."""


# ── Class labels ──────────────────────────────────────────────────────────────

ORDINAL_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]


def bin_label_names(n: int) -> list[str]:
    """Ordered text labels for n discretised classes, lowest first."""
    names = {
        2: ["Low", "High"],
        3: ["Low", "Medium", "High"],
        4: ["Low", "Medium", "High", "Very High"],
        5: ORDINAL_LABELS,
    }
    return names.get(n, [f"Level {i + 1}" for i in range(n)])


def order_class_labels(labels) -> list[str]:
    """Natural order for display: Low < Medium < High, Level 2 < Level 10,
    numeric labels by value, anything else alphabetically."""
    labels = list(set(labels))
    if all(lab in ORDINAL_LABELS for lab in labels):
        return sorted(labels, key=ORDINAL_LABELS.index)
    if all(lab.startswith("Level ") and lab[6:].isdigit() for lab in labels):
        return sorted(labels, key=lambda lab: int(lab[6:]))
    try:
        return sorted(labels, key=float)
    except ValueError:
        return sorted(labels)


# ── k-NN (TP1) ────────────────────────────────────────────────────────────────


KNN_BATCH_ROWS = 500  # test rows per distance batch: 500 x 56 000 floats = 224 MB


def euclidean_distances(X_test: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """(n_test, n_train) matrix of Euclidean distances.

    Uses |a - b|^2 = |a|^2 + |b|^2 - 2 a.b instead of building the
    (n_test, n_train, n_features) difference tensor, so memory stays
    O(n_test * n_train) on large datasets.
    """
    sq = (
        (X_test**2).sum(axis=1)[:, None]
        + (X_train**2).sum(axis=1)[None, :]
        - 2 * X_test @ X_train.T
    )
    return np.sqrt(np.maximum(sq, 0.0))


def predict_knn(dist: np.ndarray, y_train: np.ndarray, k: int) -> np.ndarray:
    """Majority vote among the k nearest neighbours.

    On a tie, the class of the nearest neighbour among the tied classes wins.
    """
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return vote(y_train[order])


def vote(neighbour_labels: np.ndarray) -> np.ndarray:
    """One prediction per row of labels, nearest neighbour first (see predict_knn)."""
    preds = []
    for labels in neighbour_labels:
        values, counts = np.unique(labels, return_counts=True)
        winners = values[counts == counts.max()]
        if len(winners) == 1:
            preds.append(winners[0])
        else:
            preds.append(next(lab for lab in labels if lab in winners))
    return np.array(preds)


def best_k(results: list[dict]) -> int:
    """k with the highest precision; the smallest such k on ties."""
    top = max(r["Precision"] for r in results)
    return min(r["k"] for r in results if r["Precision"] == top)


class KNNClassifier:
    """k-NN with z-score normalisation learned on the training set only."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if self.k > len(X):
            raise ValueError(
                f"k={self.k} is larger than the training set ({len(X)} rows)."
            )
        self.mu_ = X.mean(axis=0)
        self.sigma_ = X.std(axis=0)
        self.sigma_[self.sigma_ == 0] = 1.0
        self.X_ = (X - self.mu_) / self.sigma_
        self.y_ = np.asarray(y)
        return self

    def neighbours(self, X, batch_size: int = KNN_BATCH_ROWS) -> np.ndarray:
        """Indices of the `k` nearest training rows of each row of X, nearest first.

        Distances are computed `batch_size` test rows at a time: on MNIST the
        full 14 000 x 56 000 matrix (6 GB, plus temporaries) does not fit in memory.
        """
        X = (np.asarray(X, dtype=float) - self.mu_) / self.sigma_
        return np.vstack(
            [
                np.argsort(
                    euclidean_distances(X[i : i + batch_size], self.X_),
                    axis=1,
                    kind="stable",
                )[:, : self.k]
                for i in range(0, len(X), batch_size)
            ]
        )

    def predict_from_neighbours(self, nbrs: np.ndarray) -> np.ndarray:
        """Vote among the first `k` columns of `neighbours(X)` (lets a k sweep reuse it)."""
        return vote(self.y_[nbrs[:, : self.k]])

    def predict(self, X) -> np.ndarray:
        return self.predict_from_neighbours(self.neighbours(X))


# ── C4.5 (TP3) ────────────────────────────────────────────────────────────────


def entropy(labels) -> float:
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def gain_and_ratio(labels, groups) -> tuple[float, float]:
    """Information gain and gain ratio of a partition (groups = label subsets)."""
    total = len(labels)
    weights = np.array([len(g) for g in groups]) / total
    gain = entropy(labels) - sum(w * entropy(g) for w, g in zip(weights, groups))
    split_info = float(-(weights * np.log2(weights)).sum())
    ratio = gain / split_info if split_info > 0 else 0.0
    return gain, ratio


def pessimistic_errors(n: int, errors: int, confidence: float) -> float:
    """Upper bound (Clopper-Pearson) on the number of errors, as in C4.5."""
    if errors >= n:
        return float(n)
    return n * float(beta.ppf(1 - confidence, errors + 1, n - errors))


def _entropy_rows(counts: np.ndarray) -> np.ndarray:
    """Entropy of each row of a class-count matrix (same arithmetic as `entropy`)."""
    n = counts.sum(axis=1, keepdims=True)
    p = counts / n
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(counts > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -terms.sum(axis=1)


class C45Node:
    def __init__(self, counts: np.ndarray, classes: np.ndarray):
        self.counts = counts
        self.classes = classes
        self.attribute = None
        self.threshold = None
        self.children: dict = {}

    @property
    def label(self):
        return self.classes[int(np.argmax(self.counts))]

    @property
    def is_leaf(self) -> bool:
        return not self.children


class C45Classifier:
    """C4.5 decision tree (Quinlan).

    - Split criterion: gain ratio, compared only among candidate splits whose
      information gain is at least the average gain.
    - Numeric attributes: binary split at the midpoint of consecutive values.
    - Categorical attributes: one branch per value.
    - Pessimistic pruning: replace a subtree by a leaf when the leaf's estimated
      errors (Clopper-Pearson upper bound at `confidence`) are not worse.
    """

    def __init__(
        self, min_samples: int = 2, confidence: float = 0.25, prune: bool = True
    ):
        self.min_samples = min_samples
        self.confidence = confidence
        self.prune = prune

    # ── fitting ──
    def fit(self, X, y):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.codes_ = np.searchsorted(self.classes_, y)
        self.categorical_ = {
            c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
        }
        self.columns_ = list(X.columns)
        self.root_ = self._grow(X, np.arange(len(X)))
        if self.prune:
            self._prune(self.root_)
        return self

    def _counts(self, idx: np.ndarray) -> np.ndarray:
        return np.bincount(self.codes_[idx], minlength=len(self.classes_))

    def _best_numeric_split(self, values: np.ndarray, idx: np.ndarray):
        order = np.argsort(values, kind="stable")
        v = values[order]
        codes = self.codes_[idx][order]
        distinct = np.unique(v)
        if len(distinct) < 2:
            return None
        thresholds = (distinct[:-1] + distinct[1:]) / 2
        n = len(v)
        n_left = np.searchsorted(v, thresholds, side="right")
        ok = np.minimum(n_left, n - n_left) >= self.min_samples
        if not ok.any():
            return None
        thresholds, n_left = thresholds[ok], n_left[ok]
        onehot = np.zeros((n, len(self.classes_)))
        onehot[np.arange(n), codes] = 1
        cum = onehot.cumsum(axis=0)
        left = cum[n_left - 1]
        right = cum[-1] - left
        parent = entropy(codes)
        w_left = n_left / n
        w_right = (n - n_left) / n
        gains = parent - (
            (0 + w_left * _entropy_rows(left)) + w_right * _entropy_rows(right)
        )
        split_info = -(w_left * np.log2(w_left) + w_right * np.log2(w_right))
        best = int(np.argmax(gains))  # first maximum, like the TP's strict ">"
        ratio = gains[best] / split_info[best] if split_info[best] > 0 else 0.0
        return float(gains[best]), float(ratio), float(thresholds[best])

    def _best_split(self, X, idx: np.ndarray):
        candidates = []
        labels = self.codes_[idx]
        for name in self.columns_:
            column = X[name].to_numpy()[idx]
            if name in self.categorical_:
                groups = [labels[column == val] for val in pd.unique(column)]
                if sum(len(g) >= self.min_samples for g in groups) < 2:
                    continue
                gain, ratio = gain_and_ratio(labels, groups)
                candidates.append((gain, ratio, name, None))
                continue
            found = self._best_numeric_split(column.astype(float), idx)
            if found:
                candidates.append((found[0], found[1], name, found[2]))
        candidates = [c for c in candidates if c[0] > 1e-12]
        if not candidates:
            return None
        # Quinlan: compare gain ratios only among splits with at least average gain
        mean_gain = np.mean([c[0] for c in candidates])
        kept = [c for c in candidates if c[0] >= mean_gain - 1e-12]
        return max(kept, key=lambda c: c[1])

    def _grow(self, X, idx: np.ndarray) -> C45Node:
        node = C45Node(self._counts(idx), self.classes_)
        if (node.counts > 0).sum() == 1 or len(idx) < 2 * self.min_samples:
            return node
        split = self._best_split(X, idx)
        if split is None:
            return node
        _, _, node.attribute, node.threshold = split
        column = X[node.attribute].to_numpy()[idx]
        if node.threshold is None:
            masks = {val: column == val for val in pd.unique(column)}
        else:
            column = column.astype(float)
            masks = {"<=": column <= node.threshold, ">": column > node.threshold}
        for key, mask in masks.items():
            node.children[key] = self._grow(X, idx[mask])
        return node

    # ── pruning ──
    def _leaf_errors(self, node: C45Node) -> float:
        n = int(node.counts.sum())
        return pessimistic_errors(n, n - int(node.counts.max()), self.confidence)

    def _prune(self, node: C45Node) -> float:
        """Bottom-up subtree replacement; returns the (sub)tree's estimated errors."""
        if node.is_leaf:
            return self._leaf_errors(node)
        subtree = sum(self._prune(child) for child in node.children.values())
        as_leaf = self._leaf_errors(node)
        if as_leaf <= subtree + 0.1:
            node.attribute, node.threshold, node.children = None, None, {}
            return as_leaf
        return subtree

    # ── prediction / inspection ──
    def _descend(self, row: dict):
        node = self.root_
        while not node.is_leaf:
            value = row[node.attribute]
            if node.threshold is None:
                if value not in node.children:
                    break
                node = node.children[value]
            else:
                node = node.children["<=" if float(value) <= node.threshold else ">"]
        return node.label

    def predict(self, X) -> np.ndarray:
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        return np.array([self._descend(row) for row in X.to_dict("records")])

    def leaves(self, node: C45Node | None = None) -> list[C45Node]:
        node = node or self.root_
        return (
            [node]
            if node.is_leaf
            else [f for c in node.children.values() for f in self.leaves(c)]
        )

    def _depth(self, node: C45Node) -> int:
        return (
            0
            if node.is_leaf
            else 1 + max(self._depth(c) for c in node.children.values())
        )

    @property
    def n_leaves(self) -> int:
        return len(self.leaves())

    @property
    def depth(self) -> int:
        return self._depth(self.root_)

    def to_text(self) -> str:
        lines = []

        def walk(node: C45Node, indent: str):
            for key, child in node.children.items():
                cond = (
                    f"{node.attribute} {key} {node.threshold:.4g}"
                    if node.threshold is not None
                    else f"{node.attribute} = {key}"
                )
                suffix = (
                    f": {child.label}  {child.counts.tolist()}" if child.is_leaf else ""
                )
                lines.append(f"{indent}{cond}{suffix}")
                walk(child, indent + "|   ")

        if self.root_.is_leaf:
            return f"{self.root_.label}  {self.root_.counts.tolist()}"
        walk(self.root_, "")
        return "\n".join(lines)


# ── CART (TP3) ────────────────────────────────────────────────────────────────

CART_FOLDS = 6
CART_MAX_ALPHAS = 20  # MNIST's pruning path has 3062 alphas: 6 folds each = 80 h


def select_ccp_alpha(alphas: np.ndarray, scores: np.ndarray) -> float:
    """Best cross-validation score; on ties the largest alpha (simplest tree)."""
    return float(alphas[np.flatnonzero(scores == scores.max())[-1]])


def fit_cart_ccp(X, y, random_state: int = 42) -> dict:
    """Gini tree pruned by cost complexity, ccp_alpha chosen by stratified CV.

    Candidate alphas come from `cost_complexity_pruning_path` on the training
    set (the last one, which prunes down to the root, is dropped). Each is scored
    by stratified k-fold CV on the training set only.
    """
    y = np.asarray(y)
    path = DecisionTreeClassifier(
        criterion="gini", random_state=random_state
    ).cost_complexity_pruning_path(X, y)
    alphas = path.ccp_alphas[:-1]
    if len(alphas) == 0:  # the full tree is already a single leaf
        alphas = path.ccp_alphas[:1]
    if len(alphas) > CART_MAX_ALPHAS:  # evenly spread over the path, ends included
        alphas = alphas[
            np.linspace(0, len(alphas) - 1, CART_MAX_ALPHAS).round().astype(int)
        ]
    # stratified folds need at least n_folds rows of every class
    n_folds = int(min(CART_FOLDS, np.unique(y, return_counts=True)[1].min()))
    if n_folds < 2:
        scores = np.zeros(len(alphas))
    else:
        folds = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=random_state
        )
        scores = np.array(
            [
                cross_val_score(
                    DecisionTreeClassifier(
                        criterion="gini", ccp_alpha=a, random_state=random_state
                    ),
                    X,
                    y,
                    cv=folds,
                    n_jobs=-1,  # folds in parallel
                ).mean()
                for a in alphas
            ]
        )
    alpha = select_ccp_alpha(alphas, scores)
    return {
        "unpruned": DecisionTreeClassifier(
            criterion="gini", random_state=random_state
        ).fit(X, y),
        "pruned": DecisionTreeClassifier(
            criterion="gini", ccp_alpha=alpha, random_state=random_state
        ).fit(X, y),
        "alphas": alphas,
        "scores": scores,
        "alpha": alpha,
        "n_folds": n_folds,
    }


# ── MLP (TP5) ─────────────────────────────────────────────────────────────────

MLP_HIDDEN = (16, 8)
MLP_MAX_ITER = 1800
MLP_FOLDS = 7
MLP_EXPERIMENTS = {
    "Architecture": [
        ("hidden_layer_sizes", v) for v in [(4,), (16,), (16, 8), (64, 32), (32, 16, 8)]
    ],
    "Activation": [("activation", v) for v in ["relu", "tanh", "logistic", "identity"]],
    "Alpha": [("alpha", v) for v in [1e-5, 1e-4, 1e-2, 1.0, 10.0]],
    "Learning rate": [("learning_rate_init", v) for v in [1e-4, 1e-3, 1e-2, 1e-1]],
}


def _mlp_pipeline(random_state: int, **params):
    settings = {
        "hidden_layer_sizes": MLP_HIDDEN,
        "activation": "relu",
        "max_iter": MLP_MAX_ITER,
    }
    settings.update(params)
    # The scaler is part of the pipeline, so it only ever learns from the data it is fitted on.
    return make_pipeline(
        StandardScaler(), MLPClassifier(random_state=random_state, **settings)
    )


def fit_mlp(X, y, random_state: int = 42, max_iter: int = MLP_MAX_ITER) -> dict:
    """Fit the TP5 network and report convergence, iterations, loss and layer sizes."""
    model = _mlp_pipeline(random_state, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    net = model.steps[-1][1]
    return {
        "model": model,
        "converged": not any(
            issubclass(w.category, ConvergenceWarning) for w in caught
        ),
        "n_iter": int(net.n_iter_),
        "max_iter": max_iter,
        "loss": float(net.loss_),
        "loss_curve": list(net.loss_curve_),
        "layers": [
            int(net.n_features_in_),
            *net.hidden_layer_sizes,
            int(net.n_outputs_),
        ],
        "out_activation": net.out_activation_,
    }


def mlp_param_study(
    X_tr,
    y_tr,
    X_te,
    y_te,
    random_state: int = 42,
    experiments=None,
    n_folds: int = MLP_FOLDS,
    on_progress=None,
):
    """TP5: vary one parameter at a time; CV on the training set, then test accuracy.

    `on_progress(done, total, label)` is called after each configuration (the full
    study trains 18 configurations x k folds and can take about a minute).
    """
    experiments = experiments or MLP_EXPERIMENTS
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    n_folds = int(min(n_folds, np.unique(y_tr, return_counts=True)[1].min()))
    folds = StratifiedKFold(
        n_splits=max(n_folds, 2), shuffle=True, random_state=random_state
    )
    rows = []
    total = sum(len(trials) for trials in experiments.values())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for family, trials in experiments.items():
            for param, value in trials:
                pipe = _mlp_pipeline(random_state, **{param: value})
                cv = cross_val_score(pipe, X_tr, y_tr, cv=folds, scoring="accuracy")
                pred = pipe.fit(X_tr, y_tr).predict(X_te)
                rows.append(
                    {
                        "Parameter": family,
                        "Value": str(value),
                        "CV mean": float(cv.mean()),
                        "CV std": float(cv.std()),
                        "Test accuracy": float((pred == y_te).mean()),
                        "Test errors": int((pred != y_te).sum()),
                    }
                )
                if on_progress:
                    on_progress(len(rows), total, f"{family}: {value}")
    return rows
