"""
cleaning.py

Data cleaning & preprocessing pipeline for FIES 2012 Vol. 1.

Input : data/raw/FIES_PUF_2012_Vol.1.csv
Output: data/processed/fies_puf_2012_vol1.csv
"""

import os
import pandas as pd


RAW_PATH = "data/raw/FIES_PUF_2012_Vol.1.csv"
CLEAN_PATH = "data/processed/fies_puf_2012_vol1.csv"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df


def convert_object_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", ""),
                    errors="coerce"
                )
            except Exception:
                # keep as object if conversion fails
                pass
    return df


def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Impute NaNs with 0 (after manual inspection for FIES)
    df.fillna(0, inplace=True)

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"Found {dup_count} duplicate rows. Removing…")
        df = df.drop_duplicates()
    else:
        print("No duplicate rows detected.")
    return df


def drop_redundant_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    food_components = [
        "t_bread", "t_meat", "t_fish", "t_milk", "t_oil", "t_fruit",
        "t_veg", "t_sugar", "t_food_nec", "t_coffee", "t_mineral",
        "t_alcohol", "t_tobacco", "t_other_veg", "t_food_home",
        "t_food_outside",
        # NOTE: we KEEP t_food as target, so do NOT include it here.
    ]

    household_identifiers = [
        "w_oid", "w_shsn", "w_hcn", "rstr", "psu", "bweight", "rfact",
    ]

    admin_vars = [
        "wages", "t_actrent", "t_imputed_rent", "t_bimputed_rent",
        "t_totex", "t_totdis", "t_torec",
    ]

    decile_vars = [
        "pop_adj", "natpc", "natdc", "regdc", "regpc",
    ]

    drop_list = food_components + household_identifiers + admin_vars + decile_vars
    present = [c for c in drop_list if c in df.columns]

    print(f"Dropping {len(present)} redundant/leakage-prone columns…")
    df.drop(columns=present, inplace=True, errors="ignore")
    return df


def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"Raw CSV not found at {RAW_PATH}. "
            "Make sure fies_puf_2012_vol1.csv is in data/raw/."
        )

    print(f"Loading raw data from {RAW_PATH} …")
    df = pd.read_csv(RAW_PATH)
    print("Raw data shape:", df.shape)

    print("\nNormalizing column names…")
    df = normalize_columns(df)

    print("\nConverting object columns to numeric where possible…")
    df = convert_object_to_numeric(df)

    print("\nHandling missing values and duplicates…")
    df = handle_missing_and_duplicates(df)

    print("\nDropping redundant / leakage-prone features…")
    df = drop_redundant_features(df)

    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    print("\n✅ Cleaning complete.")
    print("Cleaned data saved to:", CLEAN_PATH)
    print("Final shape:", df.shape)


if __name__ == "__main__":
    main()
    
