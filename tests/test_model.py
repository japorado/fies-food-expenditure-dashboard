"""Checks on the shipped model (app/model.pkl) and the shared modeling helpers."""

from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.metrics import r2_score

from src.modeling import FEATURES, PROCESSED_PATH, load_processed, make_xy, split

MODEL_PATH = Path("app/model.pkl")


def test_shipped_model_payload_matches_feature_list():
    payload = joblib.load(MODEL_PATH)
    assert payload["features"] == FEATURES
    row = np.zeros((1, len(FEATURES)))
    assert np.isfinite(payload["model"].predict(row)).all()


@pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="cleaned data not present")
def test_shipped_model_beats_the_mean_baseline_on_holdout():
    payload = joblib.load(MODEL_PATH)
    X, y = make_xy(load_processed(), payload["features"])
    _, X_test, _, y_test = split(X, y)
    r2 = r2_score(y_test, payload["model"].predict(X_test))
    # A mean-only model scores about 0. The shipped linear model is ~0.6.
    assert r2 > 0.5
