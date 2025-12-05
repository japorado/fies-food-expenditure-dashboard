"""
db_upload.py

Loads the cleaned FIES CSV and uploads it to Supabase PostgreSQL.

Table name in Supabase: fies_puf_2012_vol1
"""

import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv


TABLE_NAME = "fies_puf_2012_vol1"
CLEAN_PATH = "data/processed/fies_puf_2012_vol1.csv"


def get_engine():
    load_dotenv()
    db_url = os.getenv("SUPABASE_DB_URL")

    if db_url is None:
        raise ValueError(
            "SUPABASE_DB_URL is not set in .env.\n"
            "Example:\nSUPABASE_DB_URL=postgresql://USER:PASSWORD@HOST:PORT/postgres"
        )

    db_url = db_url.strip()
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    engine = create_engine(db_url, pool_pre_ping=True)
    return engine


def upload_cleaned_to_supabase():
    if not os.path.exists(CLEAN_PATH):
        raise FileNotFoundError(
            f"Cleaned CSV not found at {CLEAN_PATH}. "
            "Run cleaning.py first."
        )

    print("🔌 Connecting to Supabase…")
    engine = get_engine()

    print("Testing connection with SELECT 1…")
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1"))
        print("SELECT 1 result:", result.scalar())
    print("✅ Connection OK.\n")

    print(f"📂 Loading cleaned data from {CLEAN_PATH} …")
    df = pd.read_csv(CLEAN_PATH)
    print("Data shape:", df.shape)

    print(f"\n⬆️ Uploading to Supabase table '{TABLE_NAME}' …")
    df.to_sql(
        TABLE_NAME,
        con=engine,
        if_exists="replace",  # safe for development; recreates table
        index=False,
        chunksize=5000,
        method="multi",
    )
    print("✅ Upload complete.")

    print("\nVerifying first 5 rows from Supabase…")
    check_df = pd.read_sql(f"SELECT * FROM {TABLE_NAME} LIMIT 5;", con=engine)
    print(check_df)


if __name__ == "__main__":
    upload_cleaned_to_supabase()
