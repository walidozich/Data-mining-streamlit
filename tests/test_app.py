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


# ── C4.5 (TP3) ────────────────────────────────────────────────────────────────


def test_c45_detail_compares_pruned_and_unpruned(iris_df):
    at = _split_iris(iris_df)
    selectbox(at, "Model").select("C4.5").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    res = at.session_state["single_model_results"]
    assert float(metrics(at)["Accuracy"].rstrip("%")) > 80
    stats = res["c45_stats"]
    assert set(stats) == {"C4.5 unpruned", "C4.5 pruned"}
    assert stats["C4.5 pruned"]["Leaves"] <= stats["C4.5 unpruned"]["Leaves"]


def test_c45_uses_raw_categorical_columns_for_multiway_splits():
    # One-hot encoding would turn "colour" into binary dummies; C4.5 (TP3) must
    # see the original column and branch once per category.
    df = pd.DataFrame(
        {
            "colour": ["red", "green", "blue"] * 20,
            "noise": np.random.default_rng(0).normal(size=60),
            "label": ["x", "y", "z"] * 20,
        }
    )
    at = start_app(df)
    selectbox(at, "Target column").select("label").run()
    button(at, "Split Dataset").click().run()
    selectbox(at, "Model").select("C4.5").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    root = at.session_state["single_model_results"]["c45_tree"].root_
    assert root.attribute == "colour"
    assert set(root.children) == {"red", "green", "blue"}


def test_c45_large_tree_shown_as_text_rules():
    # label alternates every 0.05 on x -> ~40 pure intervals -> a tree too big to draw
    x = np.linspace(0, 2, 400)
    df = pd.DataFrame(
        {"x": x, "label": np.where(np.floor(x * 20) % 2 == 0, "even", "odd")}
    )
    at = start_app(df)
    selectbox(at, "Target column").select("label").run()
    button(at, "Split Dataset").click().run()
    selectbox(at, "Model").select("C4.5").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    assert at.session_state["single_model_results"]["c45_tree"].n_leaves > 30
    assert any("too many to draw" in i.value for i in at.info)
    assert any("x <=" in c.value for c in at.code)


def test_c45_included_in_model_comparison(iris_df):
    at = _split_iris(iris_df)
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    assert "C4.5" in set(at.session_state["comparison_df"]["Model"])


# ── CART (TP3) ────────────────────────────────────────────────────────────────


def test_cart_detail_shows_alpha_curve_and_pruning(iris_df):
    at = _split_iris(iris_df)
    selectbox(at, "Model").select("CART").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    res = at.session_state["single_model_results"]
    assert float(metrics(at)["Accuracy"].rstrip("%")) > 80
    assert set(res["cart_stats"]) == {"CART unpruned", "CART pruned"}
    assert len(res["cart_path"]["alphas"]) == len(res["cart_path"]["scores"])


def test_comparison_has_cart_and_relabelled_unpruned_tree(iris_df):
    at = _split_iris(iris_df)
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    models = set(at.session_state["comparison_df"]["Model"])
    assert {"CART", "Decision Tree (unpruned)"} <= models
    assert "Decision Tree" not in models


# ── MLP (TP5) ─────────────────────────────────────────────────────────────────


def test_mlp_detail_shows_convergence_and_probabilities(iris_df):
    at = _split_iris(iris_df)
    selectbox(at, "Model").select("MLP").run()
    button(at, "Train & Evaluate").click().run()
    assert_no_exception(at)
    res = at.session_state["single_model_results"]
    assert float(metrics(at)["Accuracy"].rstrip("%")) > 80
    assert res["mlp_info"]["n_iter"] > 0
    proba = res["mlp_proba"]
    assert {"Actual", "Predicted"} <= set(proba.columns)
    p_cols = [c for c in proba.columns if c.startswith("P(")]
    np.testing.assert_allclose(proba[p_cols].sum(axis=1), 1.0, atol=1e-3)


def test_mlp_hyperparameter_study_runs_all_18_configurations(iris_df):
    at = _split_iris(iris_df)
    selectbox(at, "Model").select("MLP").run()
    button(at, "Train & Evaluate").click().run()
    button(at, "Run hyperparameter study").click().run(timeout=300)
    assert_no_exception(at)
    study = at.session_state["mlp_study"]
    assert len(study) == 18
    assert list(study["Parameter"].unique()) == [
        "Architecture",
        "Activation",
        "Alpha",
        "Learning rate",
    ]


def test_mlp_included_in_model_comparison(iris_df):
    at = _split_iris(iris_df)
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    assert "MLP" in set(at.session_state["comparison_df"]["Model"])


# ── Linear regression (TP4) ───────────────────────────────────────────────────


@pytest.fixture
def diabetes_df():
    from sklearn.datasets import load_diabetes

    return load_diabetes(as_frame=True, scaled=False).frame


def test_regression_available_without_classification_split(diabetes_df):
    at = start_app(diabetes_df)
    assert at.session_state["X_train"] is None  # no classification split made
    selectbox(at, "Regression target").select("target").run()
    button(at, "Fit Regression").click().run()
    assert_no_exception(at)
    res = at.session_state["reg_results"]
    assert res["multiple"]["metrics_test"]["R²"] > 0.3
    assert (
        res["simple"]["feature"] == "bmi"
    )  # default: feature most correlated with target


def test_regression_target_choices_are_numeric_only(iris_df):
    at = start_app(iris_df)
    assert "species" not in selectbox(at, "Regression target").options


def test_regression_with_missing_features_asks_to_clean(diabetes_df):
    df = diabetes_df.copy()
    df.loc[[1, 2, 3], "bp"] = np.nan
    at = start_app(df)
    selectbox(at, "Regression target").select("target").run()
    button(at, "Fit Regression").click().run()
    assert_no_exception(at)
    assert at.session_state["reg_results"] is None
    assert any("Cleaning" in e.value for e in at.error)


def test_regression_results_cleared_when_data_changes(diabetes_df):
    at = start_app(diabetes_df)
    selectbox(at, "Regression target").select("target").run()
    button(at, "Fit Regression").click().run()
    assert at.session_state["reg_results"] is not None
    button(at, "Apply Normalisation").click().run()
    assert at.session_state["reg_results"] is None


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


# ── UX: normalisation must not scale class labels by default ──────────────────


def multiselect(at, label: str):
    matches = [m for m in at.multiselect if m.label == label]
    assert matches, f"multiselect {label!r} not rendered"
    return matches[0]


def test_normalisation_default_leaves_out_numeric_class_label():
    from sklearn.datasets import load_iris

    df = load_iris(as_frame=True).frame  # numeric "target" column: 0, 1, 2
    at = start_app(df)
    chosen = multiselect(at, "Columns to normalise").value
    assert "target" not in chosen
    assert set(chosen) == set(df.columns) - {"target"}


def test_normalisation_default_keeps_continuous_columns(iris_df):
    at = start_app(iris_df)
    chosen = multiselect(at, "Columns to normalise").value
    assert set(chosen) == set(iris_df.select_dtypes("number").columns)


# ── UX: cleaning actions are disabled when there is nothing to clean ──────────


def test_cleaning_buttons_disabled_without_missing_values(iris_df):
    at = start_app(iris_df)
    assert button(at, "Drop rows with NaN").disabled
    assert button(at, "Fill Missing Values").disabled


def test_cleaning_buttons_enabled_with_missing_values(iris_with_nan):
    at = start_app(iris_with_nan)
    assert not button(at, "Drop rows with NaN").disabled
    assert not button(at, "Fill Missing Values").disabled


# ── UX: only buttons that run something are primary ───────────────────────────


def test_run_actions_are_primary_buttons(iris_df):
    at = start_app(iris_df)
    for label in ("Run Clustering", "Split Dataset", "Apply Normalisation"):
        assert button(at, label).proto.type == "primary", label
    assert button(at, "Generate").proto.type != "primary"


def test_normalisation_confirms_with_toast(iris_df):
    at = start_app(iris_df)
    button(at, "Apply Normalisation").click().run()
    assert_no_exception(at)
    assert any("Min-Max Scaling applied to 4" in t.value for t in at.toast)


def test_target_column_defaults_to_last_column(iris_df):
    at = start_app(iris_df)
    assert selectbox(at, "Target column").value == "species"


# ── Run progress ─────────────────────────────────────────────────────────────


def status_lines(status) -> list[str]:
    return [m.value for m in status.markdown]


def test_compare_all_models_shows_finished_progress_with_time_per_model(iris_df):
    at = start_app(iris_df)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    button(at, "Compare All Models").click().run()
    assert_no_exception(at)
    (status,) = at.status
    assert status.state == "complete"
    assert status.label.startswith("Trained 9 models in ")
    lines = status_lines(status)
    for name in ["Logistic Regression", "Random Forest", "k-NN", "CART", "MLP"]:
        line = next(line for line in lines if name in line)
        assert line.rstrip().endswith(" s")


def test_compare_all_algorithms_shows_finished_progress_with_time_per_algorithm(
    iris_df,
):
    at = start_app(iris_df)
    button(at, "Compare All Algorithms").click().run()
    assert_no_exception(at)
    (status,) = at.status
    assert status.state == "complete"
    assert status.label.startswith("Ran 6 algorithms in ")
    lines = status_lines(status)
    for name in ALGOS:
        assert any(name in line and line.rstrip().endswith(" s") for line in lines)


# ── Random sample of rows ────────────────────────────────────────────────────


def number_input(at, label: str):
    matches = [w for w in at.number_input if w.label == label]
    assert matches, f"number input {label!r} not rendered"
    return matches[0]


def test_keep_random_rows_shrinks_working_data_and_clears_results(iris_df):
    at = start_app(iris_df)
    selectbox(at, "Target column").select("species").run()
    button(at, "Split Dataset").click().run()
    number_input(at, "Rows to keep").set_value(40).run()
    button(at, "Keep random rows").click().run()
    assert_no_exception(at)
    sample = at.session_state["processed_df"]
    assert len(sample) == 40
    assert sample.index.isin(iris_df.index).all() and sample.index.is_unique
    assert at.session_state["X_train"] is None  # old split discarded
    assert "Kept 40 random rows of 150" in at.toast[0].value


def test_keep_random_rows_is_reproducible(iris_df):
    runs = []
    for _ in range(2):
        at = start_app(iris_df)
        number_input(at, "Rows to keep").set_value(30).run()
        button(at, "Keep random rows").click().run()
        runs.append(at.session_state["processed_df"].index.tolist())
    assert runs[0] == runs[1]


def test_restore_original_rows_after_sampling(iris_df):
    at = start_app(iris_df)
    assert not [b for b in at.button if b.label == "Restore all rows"]
    number_input(at, "Rows to keep").set_value(30).run()
    button(at, "Keep random rows").click().run()
    button(at, "Restore all rows").click().run()
    assert_no_exception(at)
    assert len(at.session_state["processed_df"]) == 150


# ── Degenerate clustering (every point its own cluster) ──────────────────────


def test_denclue_with_every_point_its_own_cluster_does_not_crash(iris_df):
    # MNIST pixels (0-255) with the default sigma = 1 put each image in its own
    # cluster; the silhouette score is then undefined and used to raise.
    wide = iris_df.copy()
    num = wide.columns[:4]
    wide[num] = wide[num] * 1000
    wide = wide.drop_duplicates(subset=list(num))
    at = start_app(wide)
    selectbox(at, "Algorithm").select("DENCLUE").run()
    button(at, "Run Clustering").click().run()
    assert_no_exception(at)
    m = metrics(at)
    assert int(m["Clusters found"]) == len(wide)
    assert m["Silhouette Score"] == "N/A"
    assert any("its own cluster" in w.value for w in at.warning)


def test_compare_all_algorithms_survives_every_point_its_own_cluster(iris_df):
    wide = iris_df.copy()
    num = wide.columns[:4]
    wide[num] = wide[num] * 1000
    wide = wide.drop_duplicates(subset=list(num))
    at = start_app(wide)
    button(at, "Compare All Algorithms").click().run()
    assert_no_exception(at)
