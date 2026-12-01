"""CART as in TP3: Gini tree, cost-complexity pruning, ccp_alpha chosen by
stratified cross-validation on the training set only; on equal scores the
largest alpha (simplest tree) wins."""

import numpy as np
from classifiers import fit_cart_ccp, select_ccp_alpha
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def test_select_alpha_takes_best_score():
    alphas = np.array([0.0, 0.01, 0.02, 0.05])
    scores = np.array([0.90, 0.95, 0.93, 0.80])
    assert select_ccp_alpha(alphas, scores) == 0.01


def test_select_alpha_largest_on_ties():
    alphas = np.array([0.0, 0.01, 0.02, 0.05])
    scores = np.array([0.95, 0.95, 0.95, 0.80])
    assert select_ccp_alpha(alphas, scores) == 0.02


def test_cart_pruned_tree_is_not_bigger_and_alpha_is_cv_best():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.where(X[:, 0] + 0.3 * rng.normal(size=300) > 0, "p", "n")
    result = fit_cart_ccp(X, y, random_state=0)
    assert result["pruned"].get_n_leaves() <= result["unpruned"].get_n_leaves()
    assert result["pruned"].get_n_leaves() < 20  # noise is pruned away
    best = result["scores"].max()
    assert result["scores"][list(result["alphas"]).index(result["alpha"])] == best


def test_cart_iris_accuracy():
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.35, stratify=y, random_state=2611
    )
    pruned = fit_cart_ccp(X_tr, y_tr, random_state=2611)["pruned"]
    assert pruned.score(X_te, y_te) > 0.9


def test_cart_folds_shrink_for_small_classes():
    # a class with only 3 training rows cannot support 6 stratified folds
    X = np.arange(40, dtype=float).reshape(-1, 1)
    y = np.array(["a"] * 37 + ["b"] * 3)
    result = fit_cart_ccp(X, y, random_state=0)
    assert result["n_folds"] == 3


def test_cart_keeps_every_candidate_alpha_on_small_data_like_the_notebook():
    # TP3 notebook: every alpha of the pruning path except the last (root only)
    from sklearn.tree import DecisionTreeClassifier

    X, y = load_iris(return_X_y=True)
    path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y)
    result = fit_cart_ccp(X, y, random_state=0)
    np.testing.assert_array_equal(result["alphas"], path.ccp_alphas[:-1])


def test_cart_caps_candidate_alphas_on_long_pruning_paths():
    # digits has a 151-alpha path; trying them all is what made MNIST (3062
    # alphas x 6 folds) run for hours. Candidates are spread over the whole path.
    from classifiers import CART_MAX_ALPHAS
    from sklearn.datasets import load_digits
    from sklearn.tree import DecisionTreeClassifier

    X, y = load_digits(return_X_y=True)
    full = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y)
    result = fit_cart_ccp(X, y, random_state=0)
    alphas = result["alphas"]
    assert len(alphas) == CART_MAX_ALPHAS
    assert alphas[0] == full.ccp_alphas[0]  # least pruning
    assert alphas[-1] == full.ccp_alphas[-2]  # most pruning short of the root
    assert np.all(np.diff(alphas) >= 0)  # the path is sorted
    assert result["pruned"].score(X, y) > 0.8
