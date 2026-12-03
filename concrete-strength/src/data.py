"""Load and audit the concrete strength data without modifying raw observations."""

from pathlib import Path

import numpy as np
import pandas as pd

INPUT_COLUMNS = [
    "cement", "slag", "fly_ash", "water", "superplasticizer",
    "coarse_aggregate", "fine_aggregate", "age",
]
TARGET = "strength"
INGREDIENT_COLUMNS = INPUT_COLUMNS[:-1]
RAW_COLUMNS = [
    "Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
    "Coarse Aggregate", "Fine Aggregate", "Age", "Concrete compressive strength",
]
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "concrete_compressive_strength.csv"


def validate_inputs(frame: pd.DataFrame) -> None:
    """Reject impossible or undefined values; avoid imposing arbitrary design limits."""
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    values = frame[INPUT_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Input values must be finite and non-missing.")
    if (frame[INGREDIENT_COLUMNS] < 0).any().any():
        raise ValueError("Ingredient quantities cannot be negative.")
    if (frame["cement"] <= 0).any():
        raise ValueError("Cement must be greater than zero to calculate water/cement ratio.")
    if (frame["water"] <= 0).any():
        raise ValueError("Water must be greater than zero.")
    if (frame["age"] <= 0).any():
        raise ValueError("Age must be greater than zero days.")
    if ((frame["coarse_aggregate"] + frame["fine_aggregate"]) <= 0).any():
        raise ValueError("Total aggregate must be greater than zero.")


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read the supplied UCI-format CSV, retain replicates, and validate values."""
    frame = pd.read_csv(DEFAULT_PATH if path is None else path)
    if list(frame.columns) != RAW_COLUMNS:
        raise ValueError(f"Unexpected dataset columns: {list(frame.columns)}")
    frame.columns = INPUT_COLUMNS + [TARGET]
    frame = frame.apply(pd.to_numeric, errors="raise")
    validate_inputs(frame)
    if not np.isfinite(frame[TARGET]).all() or (frame[TARGET] <= 0).any():
        raise ValueError("Strength must be finite and greater than zero MPa.")
    return frame


def mix_groups(X: pd.DataFrame) -> np.ndarray:
    """Identify exact seven-ingredient mixes, regardless of age and target."""
    validate_inputs(X)
    return pd.factorize(pd.MultiIndex.from_frame(X[INGREDIENT_COLUMNS]), sort=False)[0]


def audit_data(frame: pd.DataFrame) -> dict:
    """Summarize data quality, preserving all observations and possible replicates.

    Near-duplicate pairs have the same age and differ by at most 1 kg/m³ in
    each ingredient, with at least one differing ingredient. This exploratory,
    absolute tolerance is not a claim that the batches are identical.
    """
    columns = INPUT_COLUMNS + [TARGET]
    missing_by_column = frame[columns].isna().sum().astype(int).to_dict()
    repeated = frame.groupby(INPUT_COLUMNS, dropna=False)[TARGET].agg(["size", "nunique"])
    conflicting = repeated[(repeated["size"] > 1) & (repeated["nunique"] > 1)]
    values = frame[INPUT_COLUMNS].to_numpy(dtype=float)
    near_pairs = 0
    near_pairs_different_strength = 0
    near_rows: set[int] = set()
    for i in range(len(values)):
        delta = np.abs(values[i + 1 :, :-1] - values[i, :-1])
        matched = ((values[i + 1 :, -1] == values[i, -1])
                   & np.all(delta <= 1.0, axis=1) & np.any(delta > 0, axis=1))
        indices = np.flatnonzero(matched) + i + 1
        near_pairs += len(indices)
        near_pairs_different_strength += int((frame[TARGET].iloc[indices].to_numpy() != frame[TARGET].iloc[i]).sum())
        if len(indices):
            near_rows.add(i)
            near_rows.update(indices.tolist())
    return {
        "rows": len(frame),
        "missing_by_column": missing_by_column,
        "exact_duplicate_rows": int(frame.duplicated(subset=columns).sum()),
        "repeated_input_groups_different_strength": len(conflicting),
        "rows_in_repeated_input_groups_different_strength": int(conflicting["size"].sum()),
        "near_duplicate_definition": "same age; each ingredient within 1 kg/m3; at least one ingredient differs",
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_pairs_different_strength": near_pairs_different_strength,
        "near_duplicate_rows": len(near_rows),
        "unique_exact_mixes": int(frame[INGREDIENT_COLUMNS].drop_duplicates().shape[0]),
        "water_cement_extreme_definition": "screening flag: below 0.2 or above 1.0; not proof of invalidity",
        "water_cement_extreme_rows": int(((frame["water"] / frame["cement"] < 0.2) | (frame["water"] / frame["cement"] > 1.0)).sum()),
        "water_cement_ratio_min": float((frame["water"] / frame["cement"]).min()),
        "water_cement_ratio_max": float((frame["water"] / frame["cement"]).max()),
    }

