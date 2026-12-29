"""Loading and integrity checks of the official files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import CACHE, RAW_PATTERNS, RAW_SHA256, RET, TURNOVER, VOL, raw_path

KEYS = ["ROW_ID", "TS", "ALLOCATION", "GROUP"]


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_raw() -> dict[str, bool]:
    """Compare every official file with the fingerprint recorded at download time."""
    return {name: sha256(raw_path(name)) == RAW_SHA256[name] for name in RAW_PATTERNS}


def load_train() -> pd.DataFrame:
    """Training features with the continuous `target` joined on ROW_ID."""
    x, y = pd.read_csv(raw_path("X_train")), pd.read_csv(raw_path("y_train"))
    return x.merge(y, on="ROW_ID", how="left", validate="one_to_one")


def load_test() -> pd.DataFrame:
    return pd.read_csv(raw_path("X_test"))


def load_sample() -> pd.DataFrame:
    return pd.read_csv(raw_path("sample_submission"))


def schema_errors(df: pd.DataFrame, *, train: bool) -> list[str]:
    """Structural checks; an empty list means the frame matches the documented schema."""
    errors = []
    expected = {*KEYS, *RET, *VOL, TURNOVER} | ({"target"} if train else set())
    if set(df.columns) != expected:
        errors.append(f"unexpected columns: {sorted(set(df.columns) ^ expected)}")
        return errors
    if not df["ROW_ID"].is_unique:
        errors.append("duplicated ROW_ID")
    if df.duplicated(["TS", "ALLOCATION"]).any():
        errors.append("duplicated (TS, ALLOCATION)")
    if df[KEYS].isna().any().any():
        errors.append("missing keys")
    if train and df["target"].isna().any():
        errors.append("missing target")
    if df.groupby("ALLOCATION")["GROUP"].nunique().max() > 1:
        errors.append("an allocation belongs to several groups")
    return errors


__all__ = ["CACHE", "load_train", "load_test", "load_sample", "verify_raw", "schema_errors", "sha256"]
