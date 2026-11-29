"""Naive Bayes as in TP2/3: GaussianNB vs MultinomialNB on the same split.
MultinomialNB models counts/frequencies and requires non-negative features."""

import numpy as np
import pandas as pd
from conftest import assert_no_exception, button, selectbox, start_app


def _split(df, target):
    at = start_app(df)
    selectbox(at, "Target column").select(target).run()
    button(at, "Split Dataset").click().run()
    return at


def test_both_naive_bayes_models_in_comparison(iris_df):
    at = _split(iris_df, "species")  # iris features are all >= 0
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    models = set(at.session_state["comparison_df"]["Model"])
    assert {"Gaussian NB", "Multinomial NB"} <= models


def test_gaussian_nb_detail_compares_with_multinomial(iris_df):
    at = _split(iris_df, "species")
    selectbox(at, "Model").select("Gaussian NB").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    res = at.session_state["single_model_results"]
    assert res["accuracy"] > 0.8
    assert set(res["nb_comparison"]) == {"Gaussian NB", "Multinomial NB"}


def _with_negative_feature():
    rng = np.random.default_rng(0)
    y = np.repeat(["a", "b"], 40)
    return pd.DataFrame(
        {
            "x_neg": np.where(y == "a", -1.0, 1.0) + rng.normal(0, 0.3, 80),
            "x_pos": rng.uniform(0, 1, 80),
            "label": y,
        }
    )


def test_multinomial_with_negative_features_explains_instead_of_crashing():
    at = _split(_with_negative_feature(), "label")
    selectbox(at, "Model").select("Multinomial NB").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    assert any("non-negative" in e.value for e in at.error)
    assert at.session_state["single_model_results"] is None


def test_comparison_skips_multinomial_when_features_negative():
    at = _split(_with_negative_feature(), "label")
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    models = set(at.session_state["comparison_df"]["Model"])
    assert "Gaussian NB" in models
    assert "Multinomial NB" not in models
    assert any("Multinomial NB" in w.value for w in at.warning)
