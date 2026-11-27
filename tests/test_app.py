"""End-to-end tests of the three tabs, driven through Streamlit's AppTest."""

import numpy as np
import pandas as pd
import pytest
from conftest import assert_no_exception, button, metrics, selectbox, start_app

ALGOS = ["K-Means", "K-Medoids", "AGNES", "DIANA", "DBSCAN", "DENCLUE"]


# ── Happy path ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("algo", ALGOS)
def test_each_clustering_algorithm_runs_and_reports_silhouette(iris_df, algo):
    at = start_app(iris_df)
    selectbox(at, "Algorithm").select(algo).run()
    button(at, "Run Clustering").click().run()
    assert_no_exception(at)
    m = metrics(at)
    assert int(m["Clusters found"]) >= 1
    assert m["Silhouette Score"] != ""


def test_elbow_suggests_three_clusters_on_iris(iris_df):
    at = start_app(iris_df)
    assert_no_exception(at)
    assert metrics(at)["Suggested k"] == "3"


def test_classification_pipeline_on_iris(iris_df):
    at = start_app(iris_df)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    button(at, "Compare All Models").click().run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    acc = float(metrics(at)["Accuracy"].rstrip("%"))
    assert acc > 80


# ── k-NN (TP1) ────────────────────────────────────────────────────────────────


def _split_iris(iris_df):
    at = start_app(iris_df)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    return at


def test_knn_single_model_sweeps_k_and_reports_best(iris_df):
    at = _split_iris(iris_df)
    selectbox(at, "Model").select("k-NN").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    m = metrics(at)
    assert 1 <= int(m["Best k"]) <= 10
    assert float(m["Accuracy"].rstrip("%")) > 80
    sweep = at.session_state["single_model_results"]["knn_sweep"]
    assert [row["k"] for row in sweep] == list(range(1, 11))


def test_knn_included_in_model_comparison(iris_df):
    at = _split_iris(iris_df)
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    models = at.session_state["comparison_df"]["Model"]
    assert any(m.startswith("k-NN (k=") for m in models)  # label shows the chosen k


# ── Bug: missing values in the target crashed Split Dataset ───────────────────


def test_split_ignores_rows_with_missing_target(iris_df):
    df = iris_df.copy()
    df.loc[[0, 60, 120], "species"] = np.nan
    at = start_app(df)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    assert_no_exception(at)
    n_train = len(at.session_state["X_train"])
    n_test = len(at.session_state["X_test"])
    assert n_train + n_test == 147


def test_split_with_missing_features_asks_to_clean_first(iris_with_nan):
    at = start_app(iris_with_nan)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    assert_no_exception(at)
    assert at.session_state["X_train"] is None
    assert any("Cleaning" in e.value for e in at.error)


def test_three_text_bins_are_low_medium_high():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=90), "y": rng.normal(size=90) * 50})
    at = start_app(df)
    selectbox(at, "Target column").select("y").run()
    button(at, "Split Dataset").click().run()
    assert set(at.session_state["y_train"]) == {"Low", "Medium", "High"}


# ── Bug: integer-valued continuous target was treated as ~200 classes ─────────


def test_integer_valued_numeric_target_is_discretized():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    df = pd.DataFrame(
        {
            "x1": x,
            "x2": rng.normal(size=300),
            "price": np.round(150 + 60 * x).astype(
                float
            ),  # 151.0, 75.0, ... many distinct
        }
    )
    at = start_app(df)
    selectbox(at, "Target column").select("price").run()
    button(at, "Split Dataset").click().run()
    assert_no_exception(at)
    y = pd.concat([at.session_state["y_train"], at.session_state["y_test"]])
    assert y.nunique() == 3  # default "Number of classes"


def test_small_integer_label_is_kept_as_classes():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=60), "label": [0, 1, 2] * 20})
    at = start_app(df)
    selectbox(at, "Target column").select("label").run()
    button(at, "Split Dataset").click().run()
    assert_no_exception(at)
    assert set(at.session_state["y_train"].astype(int)) == {0, 1, 2}


# ── Bug: results computed on old data survived a data change ──────────────────


def test_clustering_results_cleared_when_rows_dropped(iris_with_nan):
    at = start_app(iris_with_nan)
    button(at, "Run Clustering").click().run()
    button(at, "Drop rows with NaN").click().run()
    assert_no_exception(at)
    assert at.session_state["clust_labels"] is None


def test_split_cleared_when_data_normalised(iris_df):
    at = start_app(iris_df)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    assert at.session_state["X_train"] is not None
    button(at, "Apply Normalisation").click().run()
    assert_no_exception(at)
    assert at.session_state["X_train"] is None


# ── Bug: st.stop() in the Clustering tab blanked the Supervised tab ───────────


def test_supervised_tab_renders_for_categorical_only_data():
    df = pd.DataFrame(
        {
            "color": list("rgbrgbrgbr") * 3,
            "size": list("SMLSMLSMLS") * 3,
            "label": ["a", "b"] * 15,
        }
    )
    at = start_app(df)
    assert_no_exception(at)
    button(at, "Split Dataset")  # asserts it is rendered


def test_other_tabs_prompt_for_data_before_upload():
    from conftest import APP
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert_no_exception(at)
    infos = [i.value for i in at.info]
    assert sum("Preprocessing" in i for i in infos) == 2


# ── Bug: Fill Missing ignored int32/float32 columns for Mean/Median ───────────


def test_fill_mean_applies_to_float32_columns():
    df = pd.DataFrame(
        {
            "f32": pd.Series([1.0, 3.0, np.nan, 1.0], dtype="float32"),
            "g": [1.0, 2.0, 3.0, 4.0],
        }
    )
    at = start_app(df)
    selectbox(at, "Fill strategy").select("Mean").run()
    button(at, "Fill Missing Values").click().run()
    assert_no_exception(at)
    filled = at.session_state["processed_df"]["f32"]
    assert filled.iloc[2] == pytest.approx(5.0 / 3.0)  # mean, not mode (1.0)
