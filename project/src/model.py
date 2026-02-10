"""
model.py — Model Definitions & Hyperparameters

Central registry of models used in the classification pipeline.
Each function returns an un-fitted estimator with pre-tuned
hyperparameters.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


def get_logistic_regression():
    """Baseline linear classifier — multinomial logistic regression."""
    return LogisticRegression(
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
    )


def get_random_forest():
    """Bagging ensemble — 200-tree random forest."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1,
    )


def get_xgboost():
    """Gradient-boosted trees (XGBoost)."""
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="mlogloss",
        )
    except ImportError:
        raise ImportError(
            "XGBoost is not installed. Run: pip install xgboost"
        )


def get_svm():
    """SVM with RBF kernel."""
    return SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        random_state=42,
    )


def get_mlp():
    """Multi-layer perceptron (3-layer neural network)."""
    return MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )


def get_all_models() -> dict:
    """Return a dict of {name: model_instance} for all available models."""
    models = {
        "Logistic Regression": get_logistic_regression(),
        "Random Forest": get_random_forest(),
        "SVM (RBF)": get_svm(),
        "Neural Network (MLP)": get_mlp(),
    }
    try:
        models["XGBoost"] = get_xgboost()
    except ImportError:
        pass
    return models
