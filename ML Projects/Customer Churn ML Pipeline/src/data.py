from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn.csv"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    df = df.drop_duplicates().copy()

    if df["customerID"].isna().any() or not df["customerID"].is_unique:
        raise ValueError("Invalid customer IDs")

    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

    if df["Churn"].isna().any():
        raise ValueError("Invalid target labels")

    df["Churn"] = df["Churn"].astype(int)

    return df


def split_data(df):
    train_val, test = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["Churn"],
    )

    train, val = train_test_split(
        train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=train_val["Churn"],
    )

    return train, val, test