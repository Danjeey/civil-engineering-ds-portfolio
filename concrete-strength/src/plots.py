"""Reproducible, publication-ready figures for the concrete strength study."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import RANDOM_STATE

BLUE = "#24618b"
ORANGE = "#d17a22"


def _save(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_plots(
    pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: Any,
    y_test: Any,
    test_predictions: Any,
    comparison: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Save EDA, cross-validation, holdout and training-only SHAP figures.

    SHAP is model-agnostic and explains predictions from raw input features,
    including all pipeline preprocessing. Its independent masking can create
    unrealistic combinations of correlated mixture ingredients; it describes
    model associations, not causal effects.
    """
    del X_test  # Holdout predictions were produced by the caller.
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})

    binder = X_train["cement"] + X_train["slag"] + X_train["fly_ash"]
    ratio = X_train["water"].div(binder.where(binder > 0))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    points = ax.scatter(ratio, np.asarray(y_train), c=X_train["age"], cmap="viridis",
                        s=22, alpha=0.75, edgecolors="none")
    fig.colorbar(points, ax=ax, label="Curing age (days)")
    ax.set(title="Training data: strength and water-to-binder ratio",
           xlabel="Water-to-binder ratio (kg/kg)", ylabel="Compressive strength (MPa)")
    ax.grid(alpha=0.2)
    _save(fig, output / "strength_vs_wb_ratio.png")

    ordered = comparison.sort_values("cv_rmse_mean_mpa", ascending=False)
    labels = ordered["model"].astype(str) + " (" + ordered["stage"].astype(str) + ")"
    fig, ax = plt.subplots(figsize=(8, max(4, 0.48 * len(ordered) + 1.5)))
    colors = [ORANGE if selected else BLUE for selected in ordered["selected"]]
    ax.barh(labels, ordered["cv_rmse_mean_mpa"], xerr=ordered["cv_rmse_std_mpa"],
            color=colors, capsize=3, error_kw={"elinewidth": 1})
    ax.set(title="Grouped cross-validation: model comparison",
           xlabel="RMSE (MPa); error bars show fold standard deviation")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, output / "model_comparison.png")

    actual = np.asarray(y_test).ravel()
    predicted = np.asarray(test_predictions).ravel()
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.fill_between([low, high], [low - 5, high - 5], [low + 5, high + 5],
                    color=ORANGE, alpha=0.15, label="±5 MPa illustrative error band")
    ax.scatter(actual, predicted, s=24, color=BLUE, alpha=0.65, edgecolors="none")
    ax.plot([low, high], [low, high], color=ORANGE, linestyle="--", label="Perfect prediction")
    ax.set(title="Held-out test set: actual vs predicted strength",
           xlabel="Actual strength (MPa)", ylabel="Predicted strength (MPa)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    _save(fig, output / "actual_vs_predicted.png")

    # Bound runtime while keeping both the background and explained rows within
    # the training split. The callback restores column names for sklearn.
    background = X_train.sample(n=min(30, len(X_train)), random_state=RANDOM_STATE)
    explained = X_train.sample(n=min(100, len(X_train)), random_state=RANDOM_STATE + 1)
    columns = X_train.columns

    def predict_raw(values: Any) -> np.ndarray:
        return np.asarray(pipeline.predict(pd.DataFrame(values, columns=columns)))

    explainer = shap.PermutationExplainer(predict_raw, background, seed=RANDOM_STATE)
    values = explainer(explained, max_evals=2 * len(columns) + 1, silent=True)
    shap.summary_plot(values.values, explained, show=False, plot_size=(8, 5))
    fig = plt.gcf()
    fig.axes[0].set_title("Training sample: contributions to predicted strength")
    fig.axes[0].set_xlabel("SHAP value (MPa)")
    _save(fig, output / "shap_summary.png")

    water_index = list(columns).index("water")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter(explained["water"], values.values[:, water_index], s=24,
               color=BLUE, alpha=0.65, edgecolors="none")
    ax.axhline(0, color=ORANGE, linestyle="--", linewidth=1)
    ax.set(title="Training sample: water and its model contribution",
           xlabel="Water (kg/m³)", ylabel="Water SHAP value (MPa)")
    ax.grid(alpha=0.2)
    _save(fig, output / "shap_dependence.png")

