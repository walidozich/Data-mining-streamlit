"""Hand-written classifiers ported from the TP notebooks (no Streamlit dependency)."""

import numpy as np


class NotApplicableError(ValueError):
    """The algorithm cannot be applied to this data (e.g. negative values for MultinomialNB)."""


# ── k-NN (TP1) ────────────────────────────────────────────────────────────────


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
    neighbour_labels = y_train[order]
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

    def distances(self, X) -> np.ndarray:
        X = (np.asarray(X, dtype=float) - self.mu_) / self.sigma_
        return euclidean_distances(X, self.X_)

    def predict_from_distances(self, dist: np.ndarray) -> np.ndarray:
        """Predict from a precomputed `distances(X)` matrix (lets a k sweep reuse it)."""
        return predict_knn(dist, self.y_, self.k)

    def predict(self, X) -> np.ndarray:
        return self.predict_from_distances(self.distances(X))
