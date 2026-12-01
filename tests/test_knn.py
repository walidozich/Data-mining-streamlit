"""k-NN as specified in TP1: Euclidean distance, majority vote (ties -> nearest
neighbour among the tied classes), z-score fitted on the training set only,
k swept over 1..10 and the best k chosen by highest precision (smallest k on ties)."""

import numpy as np
import pytest
from classifiers import KNNClassifier, best_k, euclidean_distances, predict_knn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def test_euclidean_distances_hand_computed():
    X_test = np.array([[0.0, 0.0], [1.0, 1.0]])
    X_train = np.array([[3.0, 4.0], [1.0, 1.0], [0.0, 2.0]])
    expected = np.array(
        [
            [5.0, np.sqrt(2), 2.0],
            [np.sqrt(13), 0.0, np.sqrt(2)],
        ]
    )
    np.testing.assert_allclose(
        euclidean_distances(X_test, X_train), expected, atol=1e-9
    )


def test_majority_vote():
    # neighbours by distance: a, b, b  -> b wins with k=3
    dist = np.array([[0.1, 0.2, 0.3, 0.9]])
    y_train = np.array(["a", "b", "b", "a"])
    assert predict_knn(dist, y_train, 1).tolist() == ["a"]
    assert predict_knn(dist, y_train, 3).tolist() == ["b"]


def test_tie_goes_to_class_of_nearest_neighbour():
    # k=2: one "b" (nearest) and one "a" -> tie -> nearest neighbour's class "b"
    dist = np.array([[0.5, 0.1, 0.9]])
    y_train = np.array(["a", "b", "a"])
    assert predict_knn(dist, y_train, 2).tolist() == ["b"]


def test_zscore_learned_on_training_set_only():
    # A prediction must not depend on which other rows are in the test batch.
    X, y = load_iris(return_X_y=True)
    model = KNNClassifier(k=3).fit(X[:120], y[:120])
    batch = model.predict(X[120:])
    one_by_one = [model.predict(X[i : i + 1])[0] for i in range(120, 150)]
    assert batch.tolist() == one_by_one


def test_scaling_matters_large_feature_does_not_dominate():
    # feature 0 is informative, feature 1 is huge-scale noise: without z-score
    # the noise dominates the distance; with it, k-NN classifies correctly.
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    X = np.column_stack([y + rng.normal(0, 0.1, 100), rng.normal(0, 1000, 100)])
    model = KNNClassifier(k=3).fit(X[::2], y[::2])
    assert (model.predict(X[1::2]) == y[1::2]).mean() > 0.95


def test_best_k_highest_precision_smallest_on_ties():
    results = [
        {"k": 1, "Precision": 0.80},
        {"k": 2, "Precision": 0.90},
        {"k": 3, "Precision": 0.90},
        {"k": 4, "Precision": 0.85},
    ]
    assert best_k(results) == 2


def test_knn_iris_accuracy():
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )
    acc = (KNNClassifier(k=5).fit(X_tr, y_tr).predict(X_te) == y_te).mean()
    assert acc > 0.9


def test_knn_rejects_k_larger_than_training_set():
    with pytest.raises(ValueError):
        KNNClassifier(k=5).fit(np.zeros((3, 2)), np.array([0, 1, 0]))


def test_neighbours_in_batches_match_one_full_distance_matrix():
    # Large test sets are processed a few rows at a time so the full
    # (n_test, n_train) matrix never has to fit in memory; results must not change.
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.4, random_state=1)
    model = KNNClassifier(k=10).fit(X_tr, y_tr)
    Z_te = (X_te - model.mu_) / model.sigma_
    full = predict_knn(euclidean_distances(Z_te, model.X_), y_tr, 7)
    nbrs = model.neighbours(X_te, batch_size=7)
    assert nbrs.shape == (len(X_te), 10)
    model.k = 7
    assert model.predict_from_neighbours(nbrs).tolist() == full.tolist()
    assert model.predict(X_te).tolist() == full.tolist()
