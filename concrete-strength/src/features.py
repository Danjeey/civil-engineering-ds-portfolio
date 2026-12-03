"""Engineering-informed, stateless features for concrete strength models."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import INPUT_COLUMNS, validate_inputs


class ConcreteFeatures(TransformerMixin, BaseEstimator):
    """Preserve the eight inputs and add mix ratios, age, and admixture flags."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "ConcreteFeatures":
        """Validate input columns without learning information from the data."""
        self._validate(X)
        self.n_features_in_ = len(INPUT_COLUMNS)
        self.feature_names_in_ = np.asarray(INPUT_COLUMNS, dtype=object)
        return self

    @staticmethod
    def _validate(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ConcreteFeatures requires a pandas DataFrame with named columns.")
        validate_inputs(X)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add ratios and indicators, rejecting invalid denominators."""
        self._validate(X)
        result = X[INPUT_COLUMNS].copy()
        result["total_binder"] = result["cement"] + result["slag"] + result["fly_ash"]
        aggregate = result["coarse_aggregate"] + result["fine_aggregate"]
        if (result["total_binder"] <= 0).any() or (aggregate <= 0).any():
            raise ValueError("Total binder and total aggregate must be greater than zero.")
        result["water_cement_ratio"] = result["water"] / result["cement"]
        result["water_binder_ratio"] = result["water"] / result["total_binder"]
        result["aggregate_binder_ratio"] = aggregate / result["total_binder"]
        result["fine_to_total_aggregate"] = result["fine_aggregate"] / aggregate
        result["log_age"] = np.log1p(result["age"])
        for ingredient in ("slag", "fly_ash", "superplasticizer"):
            result[f"has_{ingredient}"] = (result[ingredient] > 0).astype(int)
        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError("Engineered features must be finite.")
        return result

