"""Regression tests for the concrete data and feature pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data import INPUT_COLUMNS, TARGET, load_data, mix_groups
from src.features import ConcreteFeatures


def sample_mix() -> pd.DataFrame:
    return pd.DataFrame([{
        "cement": 300.0, "slag": 50.0, "fly_ash": 25.0, "water": 150.0,
        "superplasticizer": 4.0, "coarse_aggregate": 1000.0,
        "fine_aggregate": 750.0, "age": 28.0,
    }])


def test_engineered_features_match_mix_math() -> None:
    result = ConcreteFeatures().fit_transform(sample_mix()).iloc[0]
    assert result.water_cement_ratio == pytest.approx(0.5)
    assert result.total_binder == pytest.approx(375.0)
    assert result.water_binder_ratio == pytest.approx(150.0 / 375.0)
    assert result.aggregate_binder_ratio == pytest.approx(1750.0 / 375.0)
    assert result.fine_to_total_aggregate == pytest.approx(750.0 / 1750.0)
    assert result.log_age == pytest.approx(np.log1p(28.0))
    assert (result.has_slag, result.has_fly_ash, result.has_superplasticizer) == (1, 1, 1)
    assert np.isfinite(result.to_numpy(dtype=float)).all()


@pytest.mark.parametrize("column", ["cement", "water", "age"])
def test_invalid_mix_is_rejected(column: str) -> None:
    mix = sample_mix()
    mix.loc[0, column] = 0
    with pytest.raises(ValueError):
        ConcreteFeatures().fit_transform(mix)


def test_holdout_and_cross_validation_keep_mixes_separate() -> None:
    data = load_data()
    X = data[INPUT_COLUMNS]
    groups = mix_groups(X)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(X, groups=groups))
    assert set(groups[train]).isdisjoint(groups[test])
    for fit, validation in GroupKFold(n_splits=5).split(X.iloc[train], groups=groups[train]):
        assert set(groups[train][fit]).isdisjoint(groups[train][validation])
    mix = X.iloc[[0, 0]].copy()
    mix.iloc[1, mix.columns.get_loc("age")] += 7
    assert len(set(mix_groups(mix))) == 1


def test_pipeline_produces_finite_predictions() -> None:
    data = load_data()
    X = data[INPUT_COLUMNS]
    pipeline = Pipeline([("features", ConcreteFeatures()), ("model", Ridge())])
    pipeline.fit(X.iloc[:100], data[TARGET].iloc[:100])
    prediction = pipeline.predict(X.iloc[100:105])
    assert prediction.shape == (5,)
    assert np.isfinite(prediction).all()
    assert np.all(np.abs(prediction) < 1000)


def test_saved_pipeline_inference() -> None:
    model_path = Path(__file__).resolve().parents[1] / "models" / "concrete_strength_pipeline.joblib"
    if not model_path.exists():
        pytest.skip("Run training to generate the saved pipeline.")
    pipeline = joblib.load(model_path)
    predictions = pipeline.predict(sample_mix())
    assert predictions.shape == (1,)
    assert np.isfinite(predictions).all()
    assert 0 < predictions[0] < 200
