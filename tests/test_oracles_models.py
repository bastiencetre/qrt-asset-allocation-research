"""Oracle tests for qrtlab.leadlag and qrtlab.experiment allocation models."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qrtlab.config import RET
from qrtlab.experiment import allocation_history, nested_history
from qrtlab.leadlag import factor_leadlag, own_memory


def _make_panel(n_days: int = 90, n_alloc: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_days):
        factor = rng.normal(0.0, 0.005)
        for a in range(n_alloc):
            rets = rng.normal(0.0, 0.004, size=20)
            rets[0] += 0.6 * factor
            target = 0.4 * rets[0] + rng.normal(0.0, 0.004)
            rows.append([f"DATE_{t:04d}", f"ALLOC_{a:02d}", *rets, target, t])
    return pd.DataFrame(rows, columns=["TS", "ALLOCATION", *RET, "target", "day"])


def _naive_allocation_history(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Brute-force loop implementation of allocation_history."""
    by_alloc_zy: dict[str, list[float]] = {}
    by_alloc_p: dict[str, list[float]] = {}
    for _, row in train.iterrows():
        vals = [float(row[c]) for c in RET if pd.notna(row[c])]
        if len(vals) >= 2:
            m = sum(vals) / len(vals)
            vol = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
            vol = max(vol, 1e-6)
        else:
            vol = float("nan")
        z1 = float("nan") if pd.isna(row["RET_1"]) or math.isnan(vol) else max(-5.0, min(5.0, float(row["RET_1"]) / vol))
        zy = float("nan") if pd.isna(row["target"]) or math.isnan(vol) else max(-5.0, min(5.0, float(row["target"]) / vol))
        alloc = row["ALLOCATION"]
        by_alloc_zy.setdefault(alloc, []).append(zy)
        by_alloc_p.setdefault(alloc, []).append(z1 * zy)

    drift_map: dict[str, float] = {}
    pers_map: dict[str, float] = {}
    for alloc, zys in by_alloc_zy.items():
        valid_zy = [v for v in zys if not math.isnan(v)]
        valid_p = [v for v in by_alloc_p[alloc] if not math.isnan(v)]
        n_zy = len(valid_zy)
        n_p = len(valid_p)
        drift_map[alloc] = (sum(valid_zy) / n_zy) * (n_zy / (n_zy + 500)) if n_zy else float("nan")
        pers_map[alloc] = (sum(valid_p) / n_p) * (n_p / (n_p + 500)) if n_p else float("nan")

    out_drift = [drift_map.get(a, float("nan")) for a in rows["ALLOCATION"]]
    out_pers = [pers_map.get(a, float("nan")) for a in rows["ALLOCATION"]]
    return pd.DataFrame({"ALLOC_DRIFT": out_drift, "ALLOC_PERSISTENCE": out_pers}, index=rows.index)


def test_models_unaffected_by_scored_row_targets() -> None:
    df = _make_panel(n_days=90, n_alloc=8, seed=1)
    tr = df[df["day"] < 70].copy()
    va = df[df["day"] >= 70].copy()
    va_perturbed = va.assign(target=-100.0 * va["target"] + 5.0)
    va_no_target = va.drop(columns="target")

    for fn in (
        lambda a, b: factor_leadlag(a, b, n_factors=4, alpha=100.0),
        lambda a, b: own_memory(a, b, alpha=100.0),
    ):
        base = fn(tr, va)
        assert np.isfinite(base).all()
        assert len(base) == len(va)
        np.testing.assert_array_equal(base, fn(tr, va_perturbed))
        np.testing.assert_array_equal(base, fn(tr, va_no_target))

    for fn in (allocation_history, nested_history):
        base = fn(tr, va)
        pd.testing.assert_frame_equal(base, fn(tr, va_perturbed))
        pd.testing.assert_frame_equal(base, fn(tr, va_no_target))


def test_nested_history_encode_train_unaffected_by_own_date_target() -> None:
    df = _make_panel(n_days=40, n_alloc=6, seed=2)
    base = nested_history.encode_train(df)
    for target_date in df["TS"].unique()[:5]:
        changed = df.copy()
        changed.loc[changed["TS"] == target_date, "target"] = -999.0
        mask = df["TS"] == target_date
        pd.testing.assert_frame_equal(base[mask], nested_history.encode_train(changed)[mask])


def test_allocation_history_matches_naive_loop() -> None:
    df = _make_panel(n_days=35, n_alloc=6, seed=3)
    # Include an extreme return (triggers clip at +/-5) and near-zero vol (triggers lower=1e-6).
    df.loc[df.index[0], "RET_1"] = 10.0
    df.loc[df.index[1], RET] = 0.0
    df.loc[df.index[1], "target"] = 1e-4

    tr = df[df["day"] < 25].iloc[2::2]  # non-default, non-contiguous index
    va = df[df["day"] >= 25].iloc[1::3]

    got = allocation_history(tr, va)
    expected = _naive_allocation_history(tr, va)
    pd.testing.assert_frame_equal(got, expected, rtol=1e-12, atol=1e-12)


def test_unseen_allocations_handled() -> None:
    df = _make_panel(n_days=85, n_alloc=7, seed=4)
    tr = df[(df["day"] < 70) & (df["ALLOCATION"] != "ALLOC_00")].copy()
    va = df[df["day"] >= 70].copy()
    unseen_mask = (va["ALLOCATION"] == "ALLOC_00").to_numpy()
    assert unseen_mask.any()

    p_fac = factor_leadlag(tr, va, n_factors=4, alpha=100.0)
    assert np.isfinite(p_fac).all()
    np.testing.assert_array_equal(p_fac[unseen_mask], 0.0)

    p_own = own_memory(tr, va, alpha=100.0)
    assert np.isfinite(p_own).all()
    np.testing.assert_array_equal(p_own[unseen_mask], 0.0)

    hist = allocation_history(tr, va)
    assert hist.loc[unseen_mask].isna().all().all()
    assert hist.loc[~unseen_mask].notna().all().all()

    nested = nested_history(tr, va)
    assert (nested.loc[unseen_mask] == 0.0).all().all()
    pd.testing.assert_frame_equal(nested.loc[~unseen_mask], hist.loc[~unseen_mask])


def test_partial_missing_returns_handled() -> None:
    df = _make_panel(n_days=85, n_alloc=7, seed=5)
    rng = np.random.default_rng(55)
    # Introduce scattered NaNs in RET_1..RET_5 while keeping >=2 non-NaN returns per row.
    for col in RET[:5]:
        mask = rng.random(len(df)) < 0.15
        df.loc[mask, col] = np.nan
    tr = df[df["day"] < 70].copy()
    va = df[df["day"] >= 70].copy()

    assert np.isfinite(factor_leadlag(tr, va, n_factors=4, alpha=100.0)).all()
    assert np.isfinite(own_memory(tr, va, alpha=100.0)).all()
    assert np.isfinite(nested_history(tr, va).to_numpy()).all()


def test_own_memory_handles_all_nan_returns_or_missing_target_in_train() -> None:
    df = _make_panel(n_days=85, n_alloc=6, seed=6)
    tr = df[df["day"] < 70].copy()
    va = df[df["day"] >= 70].copy()
    # One training row for ALLOC_00 has all returns missing (so trailing_vol is NaN).
    idx0 = tr.index[tr["ALLOCATION"] == "ALLOC_00"][0]
    tr.loc[idx0, RET] = np.nan

    preds = own_memory(tr, va, alpha=100.0)
    assert np.isfinite(preds).all()


def test_factor_leadlag_handles_zero_variance_factor() -> None:
    df = _make_panel(n_days=85, n_alloc=6, seed=7)
    tr = df[df["day"] < 70].copy()
    va = df[df["day"] >= 70].copy()
    # Missing RET_1 across all rows makes all factor loadings have zero std.
    tr["RET_1"] = np.nan

    preds = factor_leadlag(tr, va, n_factors=4, alpha=100.0)
    assert np.isfinite(preds).all()


def test_allocation_history_shrinkage_uses_non_missing_count() -> None:
    df = _make_panel(n_days=40, n_alloc=4, seed=8)
    tr = df[df["day"] < 30].copy()
    va = df[df["day"] >= 30].copy()
    # Drop target on 20 of 30 rows for ALLOC_00 so only 10 valid targets remain.
    alloc0_idx = tr.index[tr["ALLOCATION"] == "ALLOC_00"][:20]
    tr.loc[alloc0_idx, "target"] = np.nan

    got = allocation_history(tr, va)
    expected = _naive_allocation_history(tr, va)
    pd.testing.assert_frame_equal(got, expected, rtol=1e-12, atol=1e-12)
