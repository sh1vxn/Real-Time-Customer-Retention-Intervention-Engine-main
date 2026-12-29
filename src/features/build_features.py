"""Feature helpers shared by training, batch scoring and the API."""

import pandas as pd

from src.config import FEATURES, TARGET


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input in the canonical column order, or raise if columns are missing."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[FEATURES]


def split_xy(df: pd.DataFrame):
    return select_features(df), df[TARGET]
