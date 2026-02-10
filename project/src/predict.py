"""
predict.py — Inference Module

Loads saved model artefacts and classifies new observations.
Can be used as a library or via CLI.
"""

import sys
import joblib
import numpy as np
import pandas as pd


def load_artefacts(artefact_dir: str = "artefacts") -> dict:
    """Load model, scaler, label encoder, and feature names."""
    return {
        "model": joblib.load(f"{artefact_dir}/best_model.pkl"),
        "scaler": joblib.load(f"{artefact_dir}/scaler.pkl"),
        "label_encoder": joblib.load(f"{artefact_dir}/label_encoder.pkl"),
        "feature_names": joblib.load(f"{artefact_dir}/feature_names.pkl"),
    }


def predict(features: dict, artefact_dir: str = "artefacts") -> str:
    """
    Classify a single observation.

    Parameters
    ----------
    features : dict
        Keys must match the engineered feature names:
        ra, dec, redshift, u_g, g_r, r_i, i_z
    artefact_dir : str
        Path to saved model artefacts.

    Returns
    -------
    str   One of: 'GALAXY', 'QSO', 'STAR'
    """
    arts = load_artefacts(artefact_dir)
    df = pd.DataFrame([features])[arts["feature_names"]]
    X_scaled = arts["scaler"].transform(df.values)
    pred_label = arts["model"].predict(X_scaled)[0]
    return arts["label_encoder"].inverse_transform([pred_label])[0]


def predict_batch(df: pd.DataFrame, artefact_dir: str = "artefacts") -> np.ndarray:
    """
    Classify a DataFrame of observations.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain the engineered feature columns.
    artefact_dir : str
        Path to saved model artefacts.

    Returns
    -------
    np.ndarray of class name strings.
    """
    arts = load_artefacts(artefact_dir)
    df = df[arts["feature_names"]]
    X_scaled = arts["scaler"].transform(df.values)
    preds = arts["model"].predict(X_scaled)
    return arts["label_encoder"].inverse_transform(preds)


# ─── CLI Interface ───────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 8:
        print(
            "Usage: python -m src.predict ra dec redshift u_g g_r r_i i_z\n"
            "Example: python -m src.predict 183.5 0.07 0.634 0.92 0.30 0.16 0.10"
        )
        sys.exit(1)

    ra, dec, redshift, u_g, g_r, r_i, i_z = map(float, sys.argv[1:8])
    result = predict(
        {
            "ra": ra,
            "dec": dec,
            "redshift": redshift,
            "u_g": u_g,
            "g_r": g_r,
            "r_i": r_i,
            "i_z": i_z,
        }
    )
    print(f"Prediction: {result}")
