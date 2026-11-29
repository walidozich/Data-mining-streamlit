"""Simple and multiple linear regression ported from TP4 (no Streamlit dependency)."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from classifiers import NotApplicableError

SIGNIFICANCE = 0.05


def simple_least_squares(x, y) -> tuple[float, float]:
    """slope = cov(x, y) / var(x), intercept = mean(y) - slope * mean(x)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = x - x.mean()
    slope = np.sum(dx * (y - y.mean())) / np.sum(dx**2)
    return float(slope), float(y.mean() - slope * x.mean())


def add_constant(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def normal_equations(X, y) -> np.ndarray:
    """Solve (X'X) b = X'y; b[0] is the intercept."""
    Xc = add_constant(X)
    return np.linalg.solve(Xc.T @ Xc, Xc.T @ np.asarray(y, dtype=float))


def coefficient_tests(X, y, beta):
    """Standard errors, t statistics and two-sided p-values (Student, N - p dof)."""
    Xc = add_constant(X)
    resid = np.asarray(y, dtype=float) - Xc @ beta
    dof = Xc.shape[0] - Xc.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(s2 * np.diag(np.linalg.inv(Xc.T @ Xc)))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    return se, t, p


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "R²": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def _check_solvable(X: pd.DataFrame):
    n, p = X.shape
    if n <= p + 1:
        raise NotApplicableError(
            f"Multiple regression needs more training rows ({n}) than coefficients ({p + 1})."
        )
    if np.linalg.matrix_rank(add_constant(X)) < p + 1:
        raise NotApplicableError(
            "Features are perfectly collinear (one is a linear combination of others), "
            "so the normal equations have no unique solution. Remove the redundant column."
        )


def fit_linear_regression(
    X_tr: pd.DataFrame, y_tr, X_te: pd.DataFrame, y_te, simple_feature: str
) -> dict:
    """Everything TP4 reports for one train/test split."""
    _check_solvable(X_tr)
    y_tr = pd.Series(np.asarray(y_tr, dtype=float), index=X_tr.index)
    y_te = pd.Series(np.asarray(y_te, dtype=float), index=X_te.index)

    # ── simple: one feature, least-squares formulas, checked against scikit-learn ──
    slope, intercept = simple_least_squares(X_tr[simple_feature], y_tr)
    sk_simple = LinearRegression().fit(X_tr[[simple_feature]], y_tr)
    pred_simple_tr = sk_simple.predict(X_tr[[simple_feature]])
    pred_simple = sk_simple.predict(X_te[[simple_feature]])
    r, r_p = stats.pearsonr(X_tr[simple_feature], y_tr)
    simple = {
        "feature": simple_feature,
        "slope": slope,
        "intercept": intercept,
        "sklearn_gap": max(
            abs(sk_simple.coef_[0] - slope), abs(sk_simple.intercept_ - intercept)
        ),
        "pearson_r": float(r),
        "pearson_p": float(r_p),
        "metrics_train": regression_metrics(y_tr, pred_simple_tr),
        "metrics_test": regression_metrics(y_te, pred_simple),
        "pred_test": pred_simple,
    }

    # ── multiple: all features, normal equations, coefficient tests ──
    beta = normal_equations(X_tr, y_tr)
    sk_multi = LinearRegression().fit(X_tr, y_tr)
    pred_multi_tr = sk_multi.predict(X_tr)
    pred_multi = sk_multi.predict(X_te)
    se, t, p = coefficient_tests(X_tr, y_tr, beta)
    standardized = (
        LinearRegression().fit(StandardScaler().fit_transform(X_tr), y_tr).coef_
    )
    table = pd.DataFrame(
        {
            "Coefficient": beta[1:],
            "Standardized": standardized,
            "Std. error": se[1:],
            "t": t[1:],
            "p-value": p[1:],
        },
        index=X_tr.columns,
    )
    table["Significant"] = table["p-value"] < SIGNIFICANCE
    table = table.sort_values("Standardized", key=np.abs, ascending=False)
    multiple = {
        "intercept": float(beta[0]),
        "coefficients": table,
        "sklearn_gap": float(
            np.max(
                np.abs(np.concatenate([[sk_multi.intercept_], sk_multi.coef_]) - beta)
            )
        ),
        "metrics_train": regression_metrics(y_tr, pred_multi_tr),
        "metrics_test": regression_metrics(y_te, pred_multi),
        "pred_test": pred_multi,
    }

    # ── classification view: 1 = above the training median ──
    threshold = float(y_tr.median())
    true_cls = (y_te > threshold).astype(int).to_numpy()
    cls = {
        "Simple": (pred_simple > threshold).astype(int),
        "Multiple": (pred_multi > threshold).astype(int),
    }
    classification = {
        "threshold": threshold,
        "metrics": {
            name: {
                "Accuracy": accuracy_score(true_cls, c),
                "Precision": precision_score(true_cls, c, zero_division=0),
                "Recall": recall_score(true_cls, c, zero_division=0),
                "F1-Score": f1_score(true_cls, c, zero_division=0),
            }
            for name, c in cls.items()
        },
        "confusion": {
            name: confusion_matrix(true_cls, c, labels=[0, 1])
            for name, c in cls.items()
        },
    }

    # ── paired tests on the same test rows: Wilcoxon (|errors|), exact McNemar (classes) ──
    err_simple = np.abs(y_te.to_numpy() - pred_simple)
    err_multi = np.abs(y_te.to_numpy() - pred_multi)
    only_simple = int(
        np.sum((cls["Simple"] == true_cls) & (cls["Multiple"] != true_cls))
    )
    only_multi = int(
        np.sum((cls["Multiple"] == true_cls) & (cls["Simple"] != true_cls))
    )
    paired = {
        "wilcoxon_p": float(stats.wilcoxon(err_simple, err_multi).pvalue)
        if np.any(err_simple != err_multi)
        else 1.0,
        "only_simple_right": only_simple,
        "only_multiple_right": only_multi,
        "mcnemar_p": float(
            stats.binomtest(only_simple, only_simple + only_multi, 0.5).pvalue
        )
        if only_simple + only_multi
        else 1.0,
    }

    return {
        "simple": simple,
        "multiple": multiple,
        "classification": classification,
        "paired": paired,
        "y_test": y_te.to_numpy(),
        "x_simple_train": X_tr[simple_feature].to_numpy(),
        "x_simple_test": X_te[simple_feature].to_numpy(),
        "y_train": y_tr.to_numpy(),
    }
