"""C4.5 as in TP3: gain ratio (compared only among splits with at least average
gain), binary thresholds on numeric attributes, multi-way branches on categorical
attributes, pessimistic pruning (Clopper-Pearson upper bound, CF = 0.25)."""

import numpy as np
import pandas as pd
import pytest
from classifiers import C45Classifier, entropy, gain_and_ratio, pessimistic_errors
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def test_entropy_hand_computed():
    assert entropy(np.array(["a", "a", "b", "b"])) == pytest.approx(1.0)
    assert entropy(np.array(["a", "a", "a"])) == pytest.approx(0.0)
    # p = (1/4, 3/4): -(.25 log2 .25 + .75 log2 .75) = 0.811278
    assert entropy(np.array([0, 1, 1, 1])) == pytest.approx(0.811278, abs=1e-6)


def test_gain_and_ratio_hand_computed():
    y = np.array([0, 0, 1, 1])
    # perfect split into two halves: gain = 1, split info = 1, ratio = 1
    gain, ratio = gain_and_ratio(y, [y[:2], y[2:]])
    assert (gain, ratio) == pytest.approx((1.0, 1.0))
    # split {0} | {0,1,1}: gain = 1 - 3/4 * 0.918296 = 0.311278
    # split info = H(1/4, 3/4) = 0.811278, ratio = 0.383689
    gain, ratio = gain_and_ratio(y, [y[:1], y[1:]])
    assert gain == pytest.approx(0.311278, abs=1e-6)
    assert ratio == pytest.approx(0.383689, abs=1e-6)


def test_pessimistic_errors_zero_observed_errors():
    # Clopper-Pearson with E = 0: U = 1 - CF^(1/N); N=6, CF=0.25 -> 6 * 0.206299
    assert pessimistic_errors(6, 0, 0.25) == pytest.approx(6 * (1 - 0.25 ** (1 / 6)))


def test_pessimistic_errors_all_wrong_is_n():
    assert pessimistic_errors(5, 5, 0.25) == 5


@pytest.fixture
def iris_split():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target.map(dict(enumerate(data.target_names)))
    return train_test_split(X, y, test_size=0.35, stratify=y, random_state=2611)


def test_root_split_isolates_setosa(iris_split):
    X_tr, _, y_tr, _ = iris_split
    tree = C45Classifier().fit(X_tr, y_tr)
    left = tree.root_.children["<="]
    assert tree.root_.attribute in {"petal length (cm)", "petal width (cm)"}
    assert left.is_leaf and left.label == "setosa"


def test_pure_node_becomes_leaf():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    tree = C45Classifier().fit(X, ["a", "a", "a", "a"])
    assert tree.root_.is_leaf and tree.n_leaves == 1


def test_leaves_respect_minimum_size(iris_split):
    X_tr, _, y_tr, _ = iris_split
    tree = C45Classifier(min_samples=2, prune=False).fit(X_tr, y_tr)
    assert all(leaf.counts.sum() >= 2 for leaf in tree.leaves())


def test_pruning_shrinks_tree_on_noisy_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    y = np.where(X["a"] > 0, "p", "n")
    flip = rng.random(200) < 0.2  # 20 % label noise
    y = np.where(flip, np.where(y == "p", "n", "p"), y)
    full = C45Classifier(prune=False).fit(X, y)
    pruned = C45Classifier(prune=True).fit(X, y)
    assert pruned.n_leaves < full.n_leaves


def test_categorical_attribute_gets_multiway_branches():
    X = pd.DataFrame({"colour": ["r", "r", "g", "g", "b", "b"] * 2})
    y = ["x", "x", "y", "y", "z", "z"] * 2
    tree = C45Classifier(prune=False).fit(X, y)
    assert tree.root_.attribute == "colour"
    assert tree.root_.threshold is None
    assert set(tree.root_.children) == {"r", "g", "b"}
    assert tree.predict(pd.DataFrame({"colour": ["g", "b"]})).tolist() == ["y", "z"]


def test_unseen_category_falls_back_to_node_majority():
    X = pd.DataFrame({"colour": ["r", "r", "r", "g", "g"] * 2})
    y = ["x", "x", "x", "y", "y"] * 2
    tree = C45Classifier(prune=False).fit(X, y)
    assert tree.predict(pd.DataFrame({"colour": ["purple"]})).tolist() == ["x"]


def test_iris_test_accuracy(iris_split):
    X_tr, X_te, y_tr, y_te = iris_split
    acc = (C45Classifier().fit(X_tr, y_tr).predict(X_te) == y_te.to_numpy()).mean()
    assert acc > 0.9
