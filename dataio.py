"""Read an uploaded dataset (CSV or Weka ARFF) into a DataFrame."""

import html
import io

import numpy as np
import pandas as pd
from scipy.io import arff


def read_dataset(data: bytes, filename: str) -> pd.DataFrame:
    """Parse `data` according to the extension of `filename`.

    Raises ValueError with a readable message when the file cannot be parsed.
    """
    if filename.lower().endswith(".arff"):
        return _read_arff(data)
    return pd.read_csv(io.BytesIO(data))  # parser errors are ValueError subclasses


def _read_arff(data: bytes) -> pd.DataFrame:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")  # common for older Weka files
    # SciPy stores nominal values as ASCII bytes and fails on "Médéa"; escape
    # non-ASCII characters as &#NNN; for parsing and restore them afterwards.
    text = text.encode("ascii", "xmlcharrefreplace").decode("ascii")

    try:
        records, _meta = arff.loadarff(io.StringIO(text))
    except NotImplementedError as e:  # string / relational attributes
        raise ValueError(
            "ARFF string attributes are not supported. Convert them to nominal "
            "(Weka filter StringToNominal) or remove them, then upload again."
        ) from e
    except (ValueError, StopIteration, arff.ArffError) as e:
        raise ValueError(
            "Could not read this ARFF file (sparse rows and malformed headers "
            f"are not supported): {e}"
        ) from e

    df = pd.DataFrame(records)
    for col in df.columns:
        if df[col].dtype == object:  # nominal attribute: SciPy returns bytes
            decoded = df[col].map(
                lambda v: html.unescape(v.decode()) if isinstance(v, bytes) else v
            )
            df[col] = decoded.replace("?", np.nan)
    df.columns = [html.unescape(c) for c in df.columns]
    return df
