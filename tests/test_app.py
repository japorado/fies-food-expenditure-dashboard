"""The dashboard's prediction functions run without a browser."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("gradio")


@pytest.fixture(scope="module")
def dashboard():
    spec = importlib.util.spec_from_file_location("fies_app", Path("app/app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_single_prediction_returns_value_text_and_figure(dashboard):
    value, insight, fig = dashboard.predict_food_expenditure(
        15000, 5, 5, 40, 1, 120000, 60000, 30000, 20000, 10000,
        "Region IV-A (CALABARZON)", "Urban",
    )
    assert isinstance(value, float) and value >= 0
    assert "₱" in insight
    assert fig is not None


def test_batch_prediction_adds_column(dashboard, tmp_path):
    row = dict(zip(
        dashboard.FEATURE_COLS,
        [15000, 5, 5, 40, 1, 120000, 60000, 30000, 20000, 10000],
    ))
    csv_path = tmp_path / "in.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    summary, preview = dashboard.batch_predict_from_csv(csv_path.open("rb"))
    assert "t_food_pred" in preview.columns
    assert "Successfully" in summary
