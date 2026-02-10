"""
features.py — Domain-Specific Feature Engineering

Constructs astrophysically meaningful features from raw SDSS
photometric magnitudes:
  - Colour indices (u-g, g-r, r-i, i-z)
  - Optional: drop raw magnitudes after colour index construction.
"""

import pandas as pd

RAW_MAGNITUDE_COLS = ["u", "g", "r", "i", "z"]


def add_colour_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute colour indices — magnitude differences between adjacent
    photometric bands.

    These encode the *shape* of the spectral energy distribution (SED)
    and are the standard basis for photometric classification in
    observational astronomy.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns u, g, r, i, z.

    Returns
    -------
    pd.DataFrame with four new columns: u_g, g_r, r_i, i_z.
    """
    df = df.copy()
    df["u_g"] = df["u"] - df["g"]  # ultraviolet excess
    df["g_r"] = df["g"] - df["r"]  # blue-red gradient
    df["r_i"] = df["r"] - df["i"]  # red-infrared gradient
    df["i_z"] = df["i"] - df["z"]  # near-IR slope
    return df


def drop_raw_magnitudes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove raw magnitude columns (u, g, r, i, z) after colour
    indices have been constructed.

    Rationale: raw magnitudes are dominated by object distance/
    luminosity and are highly correlated (ρ > 0.95).  Colour indices
    capture the physically meaningful spectral *shape* while removing
    distance degeneracy.
    """
    cols = [c for c in RAW_MAGNITUDE_COLS if c in df.columns]
    return df.drop(columns=cols)


def engineer_features(
    df: pd.DataFrame, drop_magnitudes: bool = True
) -> pd.DataFrame:
    """Full feature engineering pipeline."""
    df = add_colour_indices(df)
    if drop_magnitudes:
        df = drop_raw_magnitudes(df)
    return df
