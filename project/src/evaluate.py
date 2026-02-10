"""
evaluate.py — Metrics Computation & Reporting

Computes accuracy, precision, recall, F1-score, and confusion
matrices.  Provides tabular reporting for model comparison.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def evaluate_model(
    y_true, y_pred, class_names: list[str] | None = None
) -> dict:
    """
    Compute standard classification metrics.

    Returns
    -------
    dict with keys: accuracy, precision_macro, recall_macro,
    f1_macro, confusion_matrix, classification_report (str).
    """
    report_str = classification_report(
        y_true, y_pred, target_names=class_names
    )
    print(report_str)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": report_str,
    }


def print_comparison_table(results: dict) -> None:
    """
    Print a formatted model-comparison table sorted by F1 (macro).
    """
    rows = []
    for name, metrics in results.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision_macro"],
                "Recall": metrics["recall_macro"],
                "F1 (macro)": metrics["f1_macro"],
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("F1 (macro)", ascending=False)
        .reset_index(drop=True)
    )
    df.index += 1
    print("\n" + "=" * 70)
    print("MODEL COMPARISON  (sorted by F1-macro)")
    print("=" * 70)
    print(df.to_string(float_format="{:.4f}".format))
    print("=" * 70)
