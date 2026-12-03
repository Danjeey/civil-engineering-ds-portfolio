"""Train and evaluate concrete-strength models with mix-disjoint groups.

Run from the project root with ``python -m src.train``. The untouched holdout
is scored only after training-only grouped cross-validation and tuning choose
the final model. Each group is an exact seven-ingredient mix, independent of
curing age; this evaluates generalization to unseen exact mixes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    ParameterSampler,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import RANDOM_STATE
from src.data import INPUT_COLUMNS, TARGET, audit_data, load_data, mix_groups
from src.evaluate import error_tables, regression_metrics
from src.features import ConcreteFeatures

N_SPLITS = 5
HOLDOUT_GROUP_FRACTION = 0.2
SEARCH_DRAWS = 8
LOGGER = logging.getLogger(__name__)
SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


@dataclass
class TrainingResult:
    """In-memory results; the same measurements are persisted as artifacts."""

    pipeline: Pipeline
    comparison: pd.DataFrame
    metrics: dict[str, Any]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    predictions: np.ndarray


def _pipeline(model: Any) -> Pipeline:
    """Fit every data-dependent preprocessing step inside each CV fold."""
    return Pipeline([
        ("features", ConcreteFeatures()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def _candidates() -> dict[str, Pipeline]:
    """Construct reproducible candidate models with bounded parallelism."""
    return {
        "Ridge": _pipeline(Ridge(alpha=1.0)),
        "Random Forest": _pipeline(RandomForestRegressor(
            n_estimators=200, n_jobs=1, random_state=RANDOM_STATE
        )),
        "XGBoost": _pipeline(XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            objective="reg:squarederror", n_jobs=1, random_state=RANDOM_STATE,
            verbosity=0,
        )),
        "LightGBM": _pipeline(LGBMRegressor(
            n_estimators=250, learning_rate=0.05, n_jobs=1,
            random_state=RANDOM_STATE, verbosity=-1,
        )),
    }


def _search_spaces() -> dict[str, dict[str, list[Any]]]:
    """Return bounded, predeclared search spaces for the candidate models."""
    return {
        "Ridge": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
        "Random Forest": {
            "model__n_estimators": [150, 200, 300],
            "model__max_depth": [None, 8, 14, 22],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0],
        },
        "XGBoost": {
            "model__n_estimators": [150, 250, 350],
            "model__max_depth": [2, 4, 6],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        },
        "LightGBM": {
            "model__n_estimators": [150, 250, 350],
            "model__num_leaves": [7, 15, 31],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__min_child_samples": [10, 20, 35],
        },
    }


def _cv_row(model: str, stage: str, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    """Summarize equally weighted validation-fold scores."""
    rmse = -np.asarray(scores["test_rmse"])
    return {
        "model": model,
        "stage": stage,
        "cv_rmse_mean_mpa": float(np.mean(rmse)),
        "cv_rmse_std_mpa": float(np.std(rmse)),
        "cv_mae_mean_mpa": float(-np.mean(scores["test_mae"])),
        "cv_r2_mean": float(np.mean(scores["test_r2"])),
        "selected": False,
        "best_params": "{}",
    }


def _candidate_grid(pipeline: Pipeline, space: dict[str, list[Any]]) -> list[dict[str, list[Any]]]:
    """Sample a small grid and include the initial settings as a safeguard.

    Including the initial settings means the best candidate under identical
    folds cannot be worse than the initially compared model by construction.
    """
    initial = pipeline.get_params()
    candidates = [{key: initial[key] for key in space}]
    candidates.extend(ParameterSampler(space, n_iter=min(SEARCH_DRAWS, _grid_size(space)),
                                       random_state=RANDOM_STATE))
    unique: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return [{key: [value] for key, value in candidate.items()} for candidate in unique]


def _grid_size(space: dict[str, list[Any]]) -> int:
    size = 1
    for values in space.values():
        size *= len(values)
    return size


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_training(project_dir: str | Path | None = None, make_plots: bool = True) -> TrainingResult:
    """Run grouped model selection, one final test evaluation, and reporting.

    The output path can be redirected for testing. Training data always comes
    from ``load_data()``. Five-fold means and standard deviations describe the
    selection folds, not an unbiased estimate after tuning; the untouched test
    split provides the final evaluation.
    """
    np.random.seed(RANDOM_STATE)
    root = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parents[1]
    report_dir, model_dir = root / "reports", root / "models"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    data = load_data()
    _save_json(report_dir / "data_audit.json", audit_data(data))
    X, y = data[INPUT_COLUMNS].copy(), data[TARGET].copy()
    groups = np.asarray(mix_groups(X))
    splitter = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_GROUP_FRACTION,
                                 random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    train_groups, test_groups = groups[train_idx], groups[test_idx]
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        raise RuntimeError("Holdout and training mix groups overlap.")
    if len(np.unique(train_groups)) < N_SPLITS:
        raise ValueError("Training needs at least five distinct mix groups.")
    cv = GroupKFold(n_splits=N_SPLITS)
    for fit_indices, valid_indices in cv.split(X_train, y_train, train_groups):
        if set(train_groups[fit_indices]).intersection(train_groups[valid_indices]):
            raise RuntimeError("Grouped validation contains a mix in both partitions.")

    LOGGER.info("Training on %s rows; evaluating %s unseen-mix rows.", len(X_train), len(X_test))
    # A mean-only baseline is fitted and scored first, before stronger models.
    baseline = Pipeline([("model", DummyRegressor(strategy="mean"))])
    rows = [_cv_row("Mean baseline", "baseline", cross_validate(
        baseline, X_train, y_train, groups=train_groups, cv=cv, scoring=SCORING,
        n_jobs=1, error_score="raise",
    ))]
    candidates = _candidates()
    for name, pipeline in candidates.items():
        LOGGER.info("Cross-validating %s", name)
        scores = cross_validate(pipeline, X_train, y_train, groups=train_groups, cv=cv,
                                scoring=SCORING, n_jobs=1, error_score="raise")
        rows.append(_cv_row(name, "initial", scores))

    initial = pd.DataFrame(rows).query("stage == 'initial'")
    top_two = initial.sort_values(["cv_rmse_mean_mpa", "model"]).head(2)["model"].tolist()
    searches: dict[str, GridSearchCV] = {}
    for name in top_two:
        LOGGER.info("Tuning %s using training groups only", name)
        search = GridSearchCV(
            candidates[name], _candidate_grid(candidates[name], _search_spaces()[name]),
            scoring=SCORING, refit="rmse", cv=cv, n_jobs=1, error_score="raise",
        )
        search.fit(X_train, y_train, groups=train_groups)
        searches[name] = search
        best = search.best_index_
        result = search.cv_results_
        rows.append({
            "model": name,
            "stage": "tuned",
            "cv_rmse_mean_mpa": float(-result["mean_test_rmse"][best]),
            "cv_rmse_std_mpa": float(result["std_test_rmse"][best]),
            "cv_mae_mean_mpa": float(-result["mean_test_mae"][best]),
            "cv_r2_mean": float(result["mean_test_r2"][best]),
            "selected": False,
            "best_params": json.dumps(search.best_params_, sort_keys=True),
        })

    comparison = pd.DataFrame(rows)
    tuned = comparison[comparison["stage"] == "tuned"]
    selected_index = tuned.sort_values(["cv_rmse_mean_mpa", "model"]).index[0]
    comparison.loc[selected_index, "selected"] = True
    selected_name = str(comparison.loc[selected_index, "model"])
    selected_search = searches[selected_name]
    selected_pipeline = selected_search.best_estimator_

    # The test labels are first used here, after all model and parameter choices.
    predictions = np.asarray(selected_pipeline.predict(X_test), dtype=float)
    holdout = regression_metrics(y_test, predictions)
    prediction_rows, age_errors, worst_cases = error_tables(X_test, y_test, predictions)
    metrics: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "group_definition": "Exact seven ingredient quantities; curing age excluded",
        "holdout_group_fraction_requested": HOLDOUT_GROUP_FRACTION,
        "rows": {"all": len(data), "train": len(X_train), "holdout": len(X_test)},
        "groups": {"train": len(np.unique(train_groups)),
                   "holdout": len(np.unique(test_groups)), "overlap": len(overlap)},
        "validation": {
            "method": "5-fold GroupKFold on the training partition",
            "selection_metric": "mean validation-fold RMSE (MPa)",
            "note": "CV scores are used for selection and tuning, so are not independent final estimates.",
            "tuned_models": top_two,
            "selected_cv_rmse_mpa": float(comparison.loc[selected_index, "cv_rmse_mean_mpa"]),
        },
        "selected_model": selected_name,
        "best_params": selected_search.best_params_,
        "holdout": holdout,
        "error_definition": "prediction minus actual strength; positive means overprediction",
        "worst_case_count": len(worst_cases),
    }

    comparison.to_csv(report_dir / "model_comparison.csv", index=False)
    prediction_rows.to_csv(report_dir / "holdout_predictions.csv", index=False)
    age_errors.to_csv(report_dir / "age_error_analysis.csv", index=False)
    worst_cases.to_csv(report_dir / "worst_cases.csv", index=False)
    _save_json(report_dir / "metrics.json", metrics)
    joblib.dump(selected_pipeline, model_dir / "concrete_strength_pipeline.joblib")
    X_train.sample(n=min(50, len(X_train)), random_state=RANDOM_STATE).to_csv(
        model_dir / "explanation_background.csv", index=False
    )
    ranges = {column: {"min": float(X_train[column].min()), "max": float(X_train[column].max())}
              for column in INPUT_COLUMNS}
    _save_json(model_dir / "training_ranges.json", ranges)

    if make_plots:
        from src.plots import generate_all_plots

        generate_all_plots(selected_pipeline, X_train, X_test, y_train, y_test,
                           predictions, comparison, report_dir / "figures")
    LOGGER.info("Selected %s; holdout RMSE %.2f MPa, MAE %.2f MPa, R² %.3f",
                selected_name, holdout["rmse_mpa"], holdout["mae_mpa"], holdout["r2"])
    return TrainingResult(selected_pipeline, comparison, metrics, X_train, X_test,
                          y_train, y_test, predictions)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_training()
