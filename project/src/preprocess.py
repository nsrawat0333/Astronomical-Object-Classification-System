"""
preprocess.py — Data Cleaning, Encoding & Scaling

Responsibilities:
  - Drop non-predictive survey metadata columns.
  - Encode the target variable (class → integer label).
  - Standardise features (zero mean, unit variance).
  - Perform stratified train/test split.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

METADATA_COLUMNS = [
    "objid", "specobjid", "run", "rerun",
    "camcol", "field", "plate", "mjd", "fiberid",
]


def drop_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Remove survey-specific metadata columns that carry no physical signal."""
    cols_to_drop = [c for c in METADATA_COLUMNS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def encode_target(df: pd.DataFrame, col: str = "class") -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Label-encode the target column in-place.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with encoded target.
    le : LabelEncoder
        Fitted encoder (for inverse transforms during inference).
    """
    le = LabelEncoder()
    df = df.copy()
    df[col] = le.fit_transform(df[col])
    return df, le


def scale_features(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on training data and transform both sets.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def split_data(
    df: pd.DataFrame,
    target_col: str = "class",
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Stratified train/test split."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
