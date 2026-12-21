"""
evaluate.py

Reproducible model comparison on the cleaned FIES 2012 file. It needs no
Supabase connection.

    python -m src.evaluate

Writes outputs/metrics.csv and prints a Markdown table for the README.
Each row uses the same 80/20 split (seed 42) on its own set of rows, so the
numbers are comparable but come from a single split, not cross-validation.
"""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.modeling import (
    FEATURES,
    FEATURES_NO_SPENDING,
    RANDOM_STATE,
    load_processed,
    make_xy,
    split,
)

OUTPUT_PATH = Path("outputs/metrics.csv")
# The Supabase query behind the shipped model was
# "SELECT * ... LIMIT 20000" with no ORDER BY, i.e. the first 20,000 rows.
SHIPPED_ROW_LIMIT = 20_000


def score(model, X, y) -> dict:
    """Fit on the training split and score on the held-out split."""
    X_train, X_test, y_train, y_test = split(X, y)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        "n_rows": len(y),
        "r2": r2_score(y_test, preds),
        "rmse": mean_squared_error(y_test, preds) ** 0.5,
        "mae": mean_absolute_error(y_test, preds),
    }


def run_experiments(df: pd.DataFrame, row_limit: int = SHIPPED_ROW_LIMIT) -> pd.DataFrame:
    """Compare the shipped model with a baseline and alternatives."""
    first_rows = df.head(row_limit)
    experiments = [
        ("Mean baseline (predict the average)", df, FEATURES,
         DummyRegressor()),
        ("Linear, shipped features, first 20,000 rows (the shipped model)",
         first_rows, FEATURES, LinearRegression()),
        ("Linear, shipped features, all rows", df, FEATURES,
         LinearRegression()),
        ("Linear, income + household only (no spending totals)", df,
         FEATURES_NO_SPENDING, LinearRegression()),
        ("Gradient boosting, shipped features", df, FEATURES,
         HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        ("Gradient boosting, income + household only", df,
         FEATURES_NO_SPENDING,
         HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ]

    rows = []
    for name, data, features, model in experiments:
        X, y = make_xy(data, features)
        rows.append({"model": name, **score(model, X, y)})
    return pd.DataFrame(rows)


def to_markdown(results: pd.DataFrame) -> str:
    lines = [
        "| Model | Rows | R² | RMSE (PHP) | MAE (PHP) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results.itertuples():
        lines.append(
            f"| {r.model} | {r.n_rows:,} | {round(r.r2, 3) + 0.0:.3f} | "
            f"{r.rmse:,.0f} | {r.mae:,.0f} |"
        )
    return "\n".join(lines)


def main():
    results = run_experiments(load_processed())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)
    print(to_markdown(results))
    print(f"\nSaved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
