"""MLP as in TP5: StandardScaler learned on the training set only, MLPClassifier
(16, 8) ReLU, convergence check, and a study of architecture / activation /
alpha / learning rate scored by stratified CV on the training set."""

import numpy as np
from classifiers import MLP_EXPERIMENTS, fit_mlp, mlp_param_study
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def _data():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.28, stratify=y, random_state=2026)


def test_mlp_converges_and_classifies_breast_cancer():
    X_tr, X_te, y_tr, y_te = _data()
    info = fit_mlp(X_tr, y_tr, random_state=2026)
    assert info["converged"]
    assert info["n_iter"] <= info["max_iter"]
    assert len(info["loss_curve"]) == info["n_iter"]
    assert info["layers"] == [30, 16, 8, 1]  # binary: one sigmoid output neuron
    assert (info["model"].predict(X_te) == y_te).mean() > 0.93


def test_scaler_learned_on_training_set_only():
    X_tr, _, y_tr, _ = _data()
    scaler = fit_mlp(X_tr, y_tr, random_state=0)["model"].steps[0][1]
    np.testing.assert_allclose(scaler.mean_, X_tr.mean(axis=0))


def test_non_convergence_is_reported():
    X_tr, _, y_tr, _ = _data()
    info = fit_mlp(X_tr, y_tr, random_state=0, max_iter=3)
    assert not info["converged"]


def test_default_study_covers_the_four_tp_parameter_families():
    assert set(MLP_EXPERIMENTS) == {
        "Architecture",
        "Activation",
        "Alpha",
        "Learning rate",
    }
    assert sum(len(v) for v in MLP_EXPERIMENTS.values()) == 18


def test_param_study_rows():
    X_tr, X_te, y_tr, y_te = _data()
    small = {"Activation": [("activation", "relu"), ("activation", "tanh")]}
    rows = mlp_param_study(
        X_tr, y_tr, X_te, y_te, random_state=0, experiments=small, n_folds=3
    )
    assert [r["Value"] for r in rows] == ["relu", "tanh"]
    for r in rows:
        assert 0 <= r["CV mean"] <= 1 and r["CV std"] >= 0
        assert r["Test errors"] == round((1 - r["Test accuracy"]) * len(y_te))
