"""Model-building, training, prediction and evaluation utilities."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

LABEL_COLUMNS = {"is_anomaly", "label", "target", "class"}
ID_COLUMNS = {"record_id", "id", "row_id"}


def get_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Select numeric model inputs, excluding IDs and ground-truth label columns."""
    numeric = data.select_dtypes(include="number").copy()
    drop = [c for c in numeric.columns if c.lower() in LABEL_COLUMNS | ID_COLUMNS]
    features = numeric.drop(columns=drop, errors="ignore")
    if features.empty:
        raise ValueError("No numeric feature columns found. Add at least one numeric measurement.")
    if len(features) < 10:
        raise ValueError("Please provide at least 10 rows for anomaly detection.")
    return features


def build_model(contamination: float = 0.05, random_state: int = 42) -> Pipeline:
    """Build a fresh Isolation Forest model with median imputation."""
    if not 0.001 <= contamination <= 0.5:
        raise ValueError("Contamination must be between 0.001 and 0.5.")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("detector", IsolationForest(
            n_estimators=250,
            contamination=contamination,
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1
        ))
    ])


def fit_model(
    data: pd.DataFrame, contamination: float = 0.05
) -> tuple[Pipeline, pd.DataFrame, list[str]]:
    """Fit an unsupervised model and return model, predictions and used feature names."""
    x = get_feature_frame(data)
    model = build_model(contamination)
    raw = model.fit_predict(x)
    result = data.copy()
    result["prediction"] = np.where(raw == -1, "Anomaly", "Normal")
    result["anomaly_score"] = -model.decision_function(x)
    return model, result, list(x.columns)


def evaluate_holdout(
    data: pd.DataFrame, contamination: float = 0.10, test_size: float = 0.25
) -> tuple[Pipeline, dict[str, Any], list[str]]:
    """
    Train without labels on a training split, then evaluate on a held-out split.
    The is_anomaly column is used only for evaluation, never as a model feature.
    """
    label_col = next((c for c in data.columns if c.lower() in LABEL_COLUMNS), None)
    if label_col is None:
        raise ValueError("Evaluation requires a labelled column, e.g. is_anomaly (0=normal, 1=anomaly).")
    labels = pd.to_numeric(data[label_col], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("The evaluation label must contain only 0 (normal) and 1 (anomaly).")
    x = get_feature_frame(data)
    x_train, x_test, y_train, y_test = train_test_split(
        x, labels.astype(int), test_size=test_size, random_state=42, stratify=labels
    )
    model = build_model(contamination)
    model.fit(x_train)
    raw = model.predict(x_test)
    y_pred = (raw == -1).astype(int)
    metrics = {
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "test_rows": int(len(x_test)),
    }
    return model, metrics, list(x.columns)


def predict_with_model(model: Pipeline, data: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Apply a previously trained model to rows with the same feature columns."""
    missing = [c for c in feature_columns if c not in data.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required feature columns: {', '.join(missing)}")
    x = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    raw = model.predict(x)
    result = data.copy()
    result["prediction"] = np.where(raw == -1, "Anomaly", "Normal")
    result["anomaly_score"] = -model.decision_function(x)
    return result
