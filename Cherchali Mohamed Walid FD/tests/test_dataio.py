"""Reading uploaded datasets: CSV and Weka ARFF."""

import numpy as np
import pandas as pd
import pytest

from dataio import read_dataset

WEATHER = b"""% Weka weather data
@relation weather
@attribute outlook {sunny, overcast, rainy}
@attribute temperature numeric
@attribute humidity real
@attribute windy {TRUE, FALSE}
@attribute play {yes, no}
@data
sunny,85,85,FALSE,no
overcast,83,?,FALSE,yes
?,70,96,TRUE,yes
rainy,68,80,FALSE,yes
"""


def test_arff_numeric_and_nominal_columns():
    df = read_dataset(WEATHER, "weather.arff")
    assert list(df.columns) == ["outlook", "temperature", "humidity", "windy", "play"]
    assert len(df) == 4
    assert df["temperature"].dtype == np.float64
    assert df["play"].tolist() == ["no", "yes", "yes", "yes"]  # text, not bytes


def test_arff_question_mark_is_missing_in_every_column_type():
    df = read_dataset(WEATHER, "weather.arff")
    assert np.isnan(df.loc[1, "humidity"])  # numeric
    assert pd.isna(df.loc[2, "outlook"])  # nominal: '?' must not survive as a category
    assert "?" not in set(df["outlook"].dropna())


def test_arff_quoted_names_and_values():
    data = (
        b"@RELATION iris\n"
        b"@ATTRIBUTE 'sepal length' REAL\n"
        b"@ATTRIBUTE class {'Iris-setosa','Iris-versicolor'}\n"
        b"@DATA\n5.1,'Iris-setosa'\n4.9,Iris-versicolor\n"
    )
    df = read_dataset(data, "iris.ARFF")  # extension is case-insensitive
    assert list(df.columns) == ["sepal length", "class"]
    assert df["class"].tolist() == ["Iris-setosa", "Iris-versicolor"]


def test_arff_latin1_encoding():
    data = "@relation r\n@attribute ville {Alger,Médéa}\n@data\nMédéa\n".encode(
        "latin-1"
    )
    assert read_dataset(data, "r.arff")["ville"].tolist() == ["Médéa"]


@pytest.mark.parametrize(
    "body",
    [
        b"@relation s\n@attribute name string\n@data\n'a'\n",  # string attribute
        b"@relation s\n@attribute a numeric\n@attribute b numeric\n@data\n{0 1, 1 2}\n",  # sparse
        b"hello,world\n1,2\n",  # not ARFF at all
    ],
)
def test_unsupported_arff_raises_clear_error(body):
    with pytest.raises(ValueError, match="ARFF"):
        read_dataset(body, "bad.arff")


def test_csv_still_read():
    df = read_dataset(b"a,b\n1,x\n2,y\n", "data.csv")
    assert df.to_dict("list") == {"a": [1, 2], "b": ["x", "y"]}


def test_empty_csv_raises_value_error():
    with pytest.raises(ValueError):
        read_dataset(b"", "empty.csv")
