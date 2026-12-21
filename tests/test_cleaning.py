"""Unit tests for the cleaning steps in src/cleaning.py."""

import numpy as np
import pandas as pd

from src import cleaning


def test_normalize_columns_lowercases_and_replaces_separators():
    df = pd.DataFrame(columns=[" T Food ", "W-REGN", "Age"])
    assert list(cleaning.normalize_columns(df).columns) == ["t_food", "w_regn", "age"]


def test_convert_object_to_numeric_strips_thousands_separators():
    df = pd.DataFrame({"t_food": ["1,200", "3,400.5"], "name": ["a", "b"]})
    out = cleaning.convert_object_to_numeric(df)
    assert out["t_food"].tolist() == [1200.0, 3400.5]
    assert out["name"].isna().all()  # non-numeric text becomes NaN, as written


def test_handle_missing_fills_zero_and_drops_duplicates():
    df = pd.DataFrame({"a": [1.0, 1.0, np.nan], "b": [2.0, 2.0, 3.0]})
    out = cleaning.handle_missing_and_duplicates(df)
    assert len(out) == 2
    assert out.isna().sum().sum() == 0


def test_drop_redundant_keeps_target_and_drops_food_components():
    df = pd.DataFrame(
        {"t_food": [1], "t_bread": [1], "w_oid": [1], "t_totex": [1], "age": [30]}
    )
    out = cleaning.drop_redundant_features(df)
    assert list(out.columns) == ["t_food", "age"]
