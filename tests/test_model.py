"""Automated tests for the anomaly detection pipeline and utilities."""

import numpy as np
import pandas as pd
import pytest

from src.anomaly_model import (
    build_model,
    evaluate_holdout,
    fit_model,
    get_feature_frame,
    predict_with_model,
)


def _sample_df(rows: int = 40, include_label: bool = False) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "record_id": range(rows),
            "measurement_a": [10.0 + (i % 3) for i in range(rows - 4)] + [100.0, 105.0, 110.0, 120.0],
            "measurement_b": [20.0 + (i % 4) for i in range(rows - 4)] + [200.0, 210.0, 220.0, 230.0],
        }
    )
    if include_label:
        df["is_anomaly"] = [0] * (rows - 4) + [1, 1, 1, 1]
    return df


def test_label_and_id_are_not_model_features():
    df = pd.DataFrame(
        {
            "record_id": range(12),
            "measurement": [10, 11, 9, 10, 12, 11, 9, 10, 11, 10, 9, 100],
            "is_anomaly": [0] * 11 + [1],
        }
    )
    assert list(get_feature_frame(df).columns) == ["measurement"]


def test_get_feature_frame_validation_errors():
    no_numeric = pd.DataFrame({"text": ["a"] * 12})
    with pytest.raises(ValueError, match="No numeric feature columns"):
        get_feature_frame(no_numeric)

    too_few = pd.DataFrame({"measurement": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="at least 10 rows"):
        get_feature_frame(too_few)


def test_build_model_validates_contamination():
    with pytest.raises(ValueError, match="Contamination must be between"):
        build_model(contamination=0.8)


def test_model_returns_predictions_and_scores():
    df = _sample_df(rows=30)
    df.loc[0, "measurement_a"] = np.nan  # verifies median imputation

    _, result, features = fit_model(df, contamination=0.1)
    assert len(result) == 30
    assert {"prediction", "anomaly_score"}.issubset(result.columns)
    assert set(result["prediction"]).issubset({"Normal", "Anomaly"})
    assert features == ["measurement_a", "measurement_b"]


def test_evaluate_holdout_returns_expected_metrics():
    df = _sample_df(rows=40, include_label=True)
    _, metrics, features = evaluate_holdout(df, contamination=0.1, test_size=0.25)

    assert features == ["measurement_a", "measurement_b"]
    assert set(metrics.keys()) == {"precision", "recall", "f1_score", "confusion_matrix", "test_rows"}
    assert metrics["test_rows"] == 10
    assert len(metrics["confusion_matrix"]) == 2


def test_evaluate_holdout_requires_valid_binary_labels():
    unlabelled = _sample_df(rows=20, include_label=False)
    with pytest.raises(ValueError, match="requires a labelled column"):
        evaluate_holdout(unlabelled)

    bad_labels = _sample_df(rows=20, include_label=True)
    bad_labels.loc[0, "is_anomaly"] = 2
    with pytest.raises(ValueError, match="only 0 .* and 1"):
        evaluate_holdout(bad_labels)


def test_predict_with_model_and_missing_column_error():
    train_df = _sample_df(rows=30)
    model, _, features = fit_model(train_df, contamination=0.1)

    scored = predict_with_model(model, train_df.head(5), features)
    assert len(scored) == 5
    assert {"prediction", "anomaly_score"}.issubset(scored.columns)

    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_with_model(model, train_df.drop(columns=["measurement_b"]), features)
