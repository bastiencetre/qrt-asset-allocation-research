"""Build and validate challenge submissions."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _valid_prediction(value: object) -> bool:
    return isinstance(value, (bool, np.bool_, int, np.integer)) and value in (0, 1)


def validate_submission(path_or_df: str | Path | pd.DataFrame, sample: pd.DataFrame) -> list[str]:
    """Return all detected submission format errors."""
    frame = pd.read_csv(path_or_df, dtype={"ROW_ID": str}) if not isinstance(path_or_df, pd.DataFrame) else path_or_df
    errors: list[str] = []
    if not isinstance(path_or_df, pd.DataFrame) and "prediction" in frame and frame["prediction"].dtype == bool:
        errors.append("prediction values must be written 0 or 1, not True or False")
    if list(frame.columns) != ["ROW_ID", "prediction"]:
        errors.append("columns must be exactly ROW_ID,prediction")
    if len(frame) != len(sample):
        errors.append("row count differs from sample")
    if "ROW_ID" in frame.columns:
        ids = frame["ROW_ID"]
        if ids.isna().any():
            errors.append("ROW_ID contains missing values")
        if ids.duplicated().any():
            errors.append("ROW_ID values must be unique")
        if "ROW_ID" in sample.columns:
            actual = ids.astype(str).tolist()
            expected = sample["ROW_ID"].astype(str).tolist()
            if set(actual) != set(expected):
                errors.append("ROW_ID values differ from sample")
            if actual != expected:
                errors.append("ROW_ID order differs from sample")
    if "prediction" in frame.columns:
        predictions = frame["prediction"]
        if predictions.isna().any():
            errors.append("prediction contains missing values")
        if not all(_valid_prediction(value) for value in predictions if not pd.isna(value)):
            errors.append("prediction values must be integers 0 or 1")
    return errors


def build_submission(
    row_ids: Iterable, predictions: Iterable, path: str | Path,
    sample: pd.DataFrame, overwrite: bool = False,
) -> Path:
    """Write a valid submission without replacing files by default."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise ValueError(f"file already exists: {target}")
    ids = list(row_ids)
    values = list(predictions)
    if len(ids) != len(values):
        raise ValueError("row_ids and predictions have different lengths")
    frame = pd.DataFrame({"ROW_ID": ids, "prediction": values})
    errors = validate_submission(frame, sample)
    if errors:
        raise ValueError("; ".join(errors))
    frame["prediction"] = frame["prediction"].astype(int)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def class_balance(predictions: Iterable) -> dict[int, int]:
    """Count classes and warn when every prediction is the same."""
    values = list(predictions)
    if not all(_valid_prediction(value) for value in values):
        raise ValueError("prediction values must be integers 0 or 1")
    counts = {0: sum(value == 0 for value in values), 1: sum(value == 1 for value in values)}
    if values and (counts[0] == 0 or counts[1] == 0):
        warnings.warn("constant predictions", UserWarning, stacklevel=2)
    return counts
