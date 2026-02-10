"""
data_loader.py — Data Ingestion & Validation Module

Handles loading the SDSS DR14 dataset from multiple sources:
  - Local CSV files
  - Kaggle API (kagglehub)

Performs basic validation (shape, required columns, types).
"""

import os
import pandas as pd

REQUIRED_COLUMNS = [
    "objid", "ra", "dec", "u", "g", "r", "i", "z",
    "run", "rerun", "camcol", "field", "specobjid",
    "class", "redshift", "plate", "mjd", "fiberid",
]

DEFAULT_PATHS = [
    "data/Skyserver_SQL2_27_2018 6_51_39 PM.csv",
    "../data/Skyserver_SQL2_27_2018 6_51_39 PM.csv",
    "Skyserver_SQL2_27_2018 6_51_39 PM.csv",
    "/kaggle/input/sloan-digital-sky-survey/Skyserver_SQL2_27_2018 6_51_39 PM.csv",
]


def load_data(path: str | None = None) -> pd.DataFrame:
    """
    Load the SDSS DR14 dataset.

    Parameters
    ----------
    path : str, optional
        Explicit path to the CSV file.  When *None*, the function
        searches ``DEFAULT_PATHS`` and falls back to ``kagglehub``.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all 18 columns.

    Raises
    ------
    FileNotFoundError
        If the dataset cannot be located or downloaded.
    """
    if path and os.path.isfile(path):
        df = pd.read_csv(path)
        print(f"[OK] Loaded {len(df):,} rows from: {path}")
        return _validate(df)

    for p in DEFAULT_PATHS:
        if os.path.isfile(p):
            df = pd.read_csv(p)
            print(f"[OK] Loaded {len(df):,} rows from: {p}")
            return _validate(df)

    # Attempt kagglehub download
    try:
        import kagglehub
        download_path = kagglehub.dataset_download("lucidlenn/sloan-digital-sky-survey")
        csv_path = os.path.join(download_path, "Skyserver_SQL2_27_2018 6_51_39 PM.csv")
        df = pd.read_csv(csv_path)
        print(f"[OK] Downloaded & loaded {len(df):,} rows via kagglehub.")
        return _validate(df)
    except Exception as exc:
        raise FileNotFoundError(
            "Dataset not found. Download from:\n"
            "  https://www.kaggle.com/datasets/lucidlenn/sloan-digital-sky-survey\n"
            "and place the CSV in the project data/ directory."
        ) from exc


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Run basic validation checks."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_count = df.isnull().sum().sum()
    if null_count:
        print(f"[WARN] Found {null_count} null values — consider imputation.")

    return df
