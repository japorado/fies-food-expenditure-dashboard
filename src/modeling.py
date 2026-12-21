"""
modeling.py

Shared constants and helpers for training and evaluating the FIES 2012
food-expenditure model, so train_model.py, evaluate.py and the tests agree.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_PATH = Path("data/processed/fies_puf_2012_vol1.csv")
TARGET_COL = "t_food"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Features used by the shipped dashboard model (app/model.pkl).
FEATURES = [
    "pcinc",          # per capita income
    "fsize",          # family size
    "members",        # household members
    "age",            # age of household head
    "sex",            # sex of household head (1 = male, 2 = female)
    "t_nfood",        # total non-food expenditure
    "t_housing_water",
    "t_transport",
    "t_education",
    "t_health",
]

# Income and household characteristics only: no spending totals.
FEATURES_NO_SPENDING = ["pcinc", "fsize", "members", "age", "sex"]


def load_processed(path=PROCESSED_PATH) -> pd.DataFrame:
    """Load the cleaned FIES file written by src/cleaning.py."""
    return pd.read_csv(path)


def make_xy(df: pd.DataFrame, features):
    """Return (X, y) with inf/NaN rows dropped, matching train_model.py."""
    cols = list(features) + [TARGET_COL]
    clean = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    return clean[list(features)].values, clean[TARGET_COL].values


def split(X, y):
    """The 80/20 split (seed 42) used everywhere in this project."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
