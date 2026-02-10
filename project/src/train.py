"""
train.py — Model Training Module

Orchestrates the end-to-end training pipeline:
  1. Load data
  2. Engineer features
  3. Preprocess (encode, scale, split)
  4. Train all models
  5. Evaluate and report
  6. Persist the best model via joblib
"""

import os
import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_data
from src.features import engineer_features
from src.preprocess import drop_metadata, encode_target, scale_features, split_data
from src.model import get_all_models
from src.evaluate import evaluate_model, print_comparison_table


def run_pipeline(
    data_path: str | None = None,
    test_size: float = 0.3,
    save_dir: str = "artefacts",
) -> dict:
    """
    Execute the full training pipeline.

    Parameters
    ----------
    data_path : str, optional
        Path to the SDSS CSV.
    test_size : float
        Fraction reserved for testing.
    save_dir : str
        Directory for saved models and scalers.

    Returns
    -------
    dict  {model_name: {metrics…, model, predictions}}
    """
    # 1. Load
    raw_df = load_data(data_path)

    # 2. Feature engineering
    df = drop_metadata(raw_df)
    df = engineer_features(df, drop_magnitudes=True)

    # 3. Encode & split
    df, label_encoder = encode_target(df)
    X_train, X_test, y_train, y_test = split_data(df, test_size=test_size)

    # 4. Scale
    X_train_sc, X_test_sc, scaler = scale_features(
        X_train.values, X_test.values
    )

    # 5. Train & evaluate all models
    models = get_all_models()
    results = {}

    for name, model in models.items():
        print(f"\n{'='*50}\nTraining: {name}\n{'='*50}")
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)
        metrics = evaluate_model(y_test, preds, label_encoder.classes_)
        results[name] = {**metrics, "model": model, "predictions": preds}

    # 6. Comparison table
    print_comparison_table(results)

    # 7. Persist best model
    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(results[best_name]["model"], os.path.join(save_dir, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(save_dir, "label_encoder.pkl"))
    joblib.dump(list(X_train.columns), os.path.join(save_dir, "feature_names.pkl"))

    print(f"\n[OK] Best model ({best_name}) saved to {save_dir}/")
    return results


if __name__ == "__main__":
    run_pipeline()
