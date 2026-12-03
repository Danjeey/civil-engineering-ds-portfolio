"""Metrics and transparent error tables for the final concrete-strength holdout."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: object, y_pred: object) -> dict[str, float]:
    """Return overall metrics in MPa, with dimensionless R² for multiple rows."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(actual) != len(predicted) or len(actual) < 2:
        raise ValueError("Metrics require at least two matching observations.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Observed and predicted strengths must be finite.")
    return {
        "mae_mpa": float(mean_absolute_error(actual, predicted)),
        "rmse_mpa": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def error_tables(
    X_test: pd.DataFrame,
    y_test: object,
    predictions: object,
    n_worst: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return per-row, per-age, and largest-absolute-error tables.

    Prediction error is predicted minus observed strength: a positive value
    means the model overpredicted. Dataset row indices refer to the zero-based
    order of the immutable source CSV. Small age groups are retained and their
    sample counts reported so they are not mistaken for reliable estimates.
    """
    actual = np.asarray(y_test, dtype=float).reshape(-1)
    predicted = np.asarray(predictions, dtype=float).reshape(-1)
    if len(X_test) != len(actual) or len(actual) != len(predicted):
        raise ValueError("Test inputs, observations and predictions must align.")
    if n_worst < 1:
        raise ValueError("n_worst must be positive.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Observed and predicted strengths must be finite.")

    rows = X_test.copy().reset_index(names="dataset_row")
    rows["actual_strength_mpa"] = actual
    rows["predicted_strength_mpa"] = predicted
    rows["error_mpa"] = predicted - actual
    rows["absolute_error_mpa"] = np.abs(rows["error_mpa"])

    age_rows = []
    for age, group in rows.groupby("age", sort=True):
        error = group["error_mpa"].to_numpy()
        age_rows.append({
            "age_days": float(age),
            "count": len(group),
            "mae_mpa": float(np.mean(np.abs(error))),
            "rmse_mpa": float(np.sqrt(np.mean(np.square(error)))),
            "mean_error_mpa": float(np.mean(error)),
        })
    age_summary = pd.DataFrame(age_rows)
    worst_cases = rows.sort_values("absolute_error_mpa", ascending=False).head(n_worst)
    return rows, age_summary, worst_cases
