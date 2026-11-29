import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
sys.path.insert(0, str(ROOT))


def start_app(df: pd.DataFrame) -> AppTest:
    """Run the app with `df` already loaded (AppTest cannot drive st.file_uploader)."""
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["df"] = df
    at.session_state["processed_df"] = df.copy()
    at.session_state["_last_file_id"] = ("test.csv", 1)
    return at.run()


def button(at: AppTest, label: str):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"button {label!r} not rendered"
    return matches[0]


def selectbox(at: AppTest, label: str):
    matches = [s for s in at.selectbox if s.label == label]
    assert matches, f"selectbox {label!r} not rendered"
    return matches[0]


def metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


def assert_no_exception(at: AppTest):
    assert not at.exception, [e.value for e in at.exception]


@pytest.fixture
def iris_df() -> pd.DataFrame:
    data = load_iris(as_frame=True)
    df = data.frame.drop(columns="target")
    df["species"] = data.target.map(dict(enumerate(data.target_names)))
    return df


@pytest.fixture
def iris_with_nan(iris_df) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = iris_df.copy()
    for col in ["sepal length (cm)", "petal width (cm)", "species"]:
        df.loc[rng.choice(len(df), 8, replace=False), col] = np.nan
    return df
