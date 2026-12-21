"""
train_model.py

Trains a regression model to predict t_food and saves the trained model +
feature list to app/model.pkl.

    python -m src.train_model                 # query Supabase (needs .env)
    python -m src.train_model --source csv    # use data/processed/*.csv instead

Note: the model currently shipped in app/model.pkl was trained on the first
20,000 rows of the Supabase table (see the README for what that implies).
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib

from src.modeling import FEATURES, load_processed


TABLE_NAME = "fies_puf_2012_vol1"
MODEL_PATH = Path("app/model.pkl")
TARGET_COL = "t_food"


def get_engine():
    load_dotenv()
    db_url = os.getenv("SUPABASE_DB_URL")
    if db_url is None:
        raise ValueError(
            "SUPABASE_DB_URL is not set in .env. "
            "Example:\nSUPABASE_DB_URL=postgresql://USER:PASSWORD@HOST:PORT/postgres"
        )

    db_url = db_url.strip()
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    engine = create_engine(db_url, pool_pre_ping=True)
    return engine


def load_data_from_supabase() -> pd.DataFrame:
    engine = get_engine()
    # Limit how many rows we pull to avoid timeout / disk IO exhaustion
    ROW_LIMIT = 20000
    query = f"SELECT * FROM {TABLE_NAME} LIMIT {ROW_LIMIT};"
    print(f"📥 Querying data from Supabase table '{TABLE_NAME}' …")
    df = pd.read_sql(query, con=engine)
    print("Data shape from Supabase:", df.shape)
    return df


def select_features(df: pd.DataFrame):
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found in data. "
            "Check cleaning pipeline / Supabase table."
        )

    # Prefer interpretable core features (if present)
    preferred_features = FEATURES

    numeric = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    candidates = [c for c in preferred_features if c in numeric]

    if len(candidates) < 2:
        print("⚠️ Not enough preferred features found. Falling back to all numeric features.")
        candidates = [c for c in numeric if c != TARGET_COL]

    print("Using the following feature columns for modeling:")
    print(candidates)
    return candidates


def train_and_save_model(df: pd.DataFrame):
    feature_cols = select_features(df)

    # Keep only needed columns and drop rows with NaN
    use_cols = feature_cols + [TARGET_COL]
    df_model = df[use_cols].replace([np.inf, -np.inf], np.nan).dropna()

    print("df_model shape (after dropping NaNs):", df_model.shape)

    X = df_model[feature_cols].values
    y = df_model[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5

    print("\n📊 Model Performance:")
    print(f"R²   : {r2:.4f}")
    print(f"RMSE : {rmse:,.2f}")

    payload = {
        "model": model,
        "features": feature_cols,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, MODEL_PATH)
    print(f"\n✅ Model saved to {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train the FIES food model.")
    parser.add_argument(
        "--source",
        choices=["supabase", "csv"],
        default="supabase",
        help="where to read the cleaned data from (default: supabase)",
    )
    args = parser.parse_args()

    if args.source == "csv":
        df = load_processed()
        print("Data shape from CSV:", df.shape)
    else:
        df = load_data_from_supabase()
    train_and_save_model(df)


if __name__ == "__main__":
    main()
