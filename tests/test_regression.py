"""Linear regression as in TP4: simple regression by the least-squares formulas,
multiple regression by the normal equations, coefficient t-tests, R2/MAE/RMSE,
and classification metrics after splitting the target at the training median."""

import numpy as np
import pandas as pd
import pytest
from classifiers import NotApplicableError
from regression import (
    coefficient_tests,
    fit_linear_regression,
    normal_equations,
    regression_metrics,
    simple_least_squares,
)
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def test_simple_least_squares_hand_computed():
    # x mean 1.5, y mean 2.5; Sxy = 4, Sxx = 5 -> slope 0.8, intercept 2.5 - 0.8*1.5 = 1.3
    slope, intercept = simple_least_squares([0, 1, 2, 3], [1, 3, 2, 4])
    assert (slope, intercept) == pytest.approx((0.8, 1.3))


def test_normal_equations_match_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = 1.5 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.1, 50)
    beta = normal_equations(X, y)
    sk = LinearRegression().fit(X, y)
    np.testing.assert_allclose(beta, [sk.intercept_, *sk.coef_], atol=1e-9)


def test_coefficient_standard_error_matches_closed_form_simple_case():
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    y = 3 + 2 * x + rng.normal(0, 1, 40)
    beta = normal_equations(x.reshape(-1, 1), y)
    se, t, p = coefficient_tests(x.reshape(-1, 1), y, beta)
    resid = y - (beta[0] + beta[1] * x)
    s2 = resid @ resid / (40 - 2)
    assert se[1] == pytest.approx(np.sqrt(s2 / ((x - x.mean()) ** 2).sum()))
    assert t[1] == pytest.approx(beta[1] / se[1])
    assert p[1] < 1e-10  # strong real effect


def test_noise_feature_is_not_significant():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 2))
    y = 4 * X[:, 0] + rng.normal(0, 1, 200)  # column 1 is pure noise
    beta = normal_equations(X, y)
    _, _, p = coefficient_tests(X, y, beta)
    assert p[1] < 0.05 and p[2] > 0.05


def test_regression_metrics_hand_computed():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert regression_metrics(y, y)["R²"] == pytest.approx(1.0)
    assert regression_metrics(y, np.full(4, y.mean()))["R²"] == pytest.approx(0.0)
    m = regression_metrics(y, y + np.array([1, -1, 1, -1]))
    assert (m["MAE"], m["RMSE"]) == pytest.approx((1.0, 1.0))


def _tp4_split():
    data = load_diabetes(as_frame=True, scaled=False)
    X, y = data.data, data.target.rename("progression")
    return train_test_split(X, y, test_size=0.27, random_state=1957)


def test_reproduces_tp4_conclusion():
    X_tr, X_te, y_tr, y_te = _tp4_split()
    res = fit_linear_regression(X_tr, y_tr, X_te, y_te, simple_feature="bmi")
    simple = res["simple"]
    # TP4 conclusion: progression = 10.38 x bmi - 119.38, test R2 = 0.374, RMSE = 60.5
    assert simple["slope"] == pytest.approx(10.38, abs=0.01)
    assert simple["intercept"] == pytest.approx(-119.38, abs=0.01)
    assert simple["metrics_test"]["R²"] == pytest.approx(0.374, abs=0.001)
    assert simple["metrics_test"]["RMSE"] == pytest.approx(60.5, abs=0.05)
    # formula vs scikit-learn agree
    assert res["simple"]["sklearn_gap"] < 1e-8
    assert res["multiple"]["sklearn_gap"] < 1e-6


def test_multiple_coefficient_table_and_median_classification():
    X_tr, X_te, y_tr, y_te = _tp4_split()
    res = fit_linear_regression(X_tr, y_tr, X_te, y_te, simple_feature="bmi")
    table = res["multiple"]["coefficients"]
    assert set(table.index) == set(X_tr.columns)
    assert {
        "Coefficient",
        "Standardized",
        "Std. error",
        "t",
        "p-value",
        "Significant",
    } <= set(table.columns)
    # sorted by |standardized coefficient|, largest first
    assert list(table["Standardized"].abs()) == sorted(
        table["Standardized"].abs(), reverse=True
    )
    clf = res["classification"]
    assert clf["threshold"] == y_tr.median()
    assert set(clf["metrics"]) == {"Simple", "Multiple"}
    assert clf["confusion"]["Simple"].sum() == len(y_te)


def test_collinear_features_explained():
    X = pd.DataFrame({"a": np.arange(20.0), "b": 2 * np.arange(20.0)})
    y = pd.Series(np.arange(20.0) + np.random.default_rng(0).normal(0, 0.1, 20))
    with pytest.raises(NotApplicableError, match="collinear"):
        fit_linear_regression(X[:15], y[:15], X[15:], y[15:], simple_feature="a")
