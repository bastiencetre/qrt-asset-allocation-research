"""Oracle tests for qrtlab.chronology and qrtlab.validation using naive window-overlap loops."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RET
from qrtlab.validation import block_kfold, walk_forward


def _make_synthetic_days(
    keep_days: list[int],
    n_alloc: int = 10,
    seed: int = 0,
    grow_universe: bool = False,
) -> pd.DataFrame:
    """Build synthetic panel with known true_day, 20-day windows, and shuffled date labels."""
    rng = np.random.default_rng(seed)
    max_day = max(keep_days)
    max_alloc = n_alloc + (4 if grow_universe else 0)
    path = rng.normal(0.0, 0.004, size=(max_day + 21, max_alloc))
    labels = rng.permutation(len(keep_days))
    rows = []
    for idx, t in enumerate(keep_days):
        k_alloc = n_alloc + (4 if (grow_universe and t > max_day // 2) else 0)
        ts_label = f"DATE_{labels[idx]:04d}"
        for a in range(k_alloc):
            history = path[t + 19 - np.arange(20), a] + rng.normal(0.0, 0.0002, size=20)
            rows.append([ts_label, f"ALLOC_{a:02d}", *history, path[t + 20, a], t])
    df = pd.DataFrame(rows, columns=["TS", "ALLOCATION", *RET, "target", "true_day"])
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _assert_no_window_overlap(
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    segments: pd.DataFrame,
    cross_seg_min_gap: int = 16,
) -> None:
    """Naive nested-loop oracle checking 20-day window disjointness within segments and >15 across."""
    ts_to_day = df.drop_duplicates("TS").set_index("TS")["true_day"].to_dict()
    ts_to_seg = segments.set_index("TS")["segment"].to_dict()

    for tr_mask, va_mask in splits:
        tr_dates = set(df.loc[tr_mask, "TS"])
        va_dates = set(df.loc[va_mask, "TS"])
        assert tr_dates.isdisjoint(va_dates)
        for d_tr in tr_dates:
            t_tr = ts_to_day[d_tr]
            seg_tr = ts_to_seg[d_tr]
            win_tr = set(range(t_tr, t_tr + 20))
            for d_va in va_dates:
                t_va = ts_to_day[d_va]
                seg_va = ts_to_seg[d_va]
                if seg_tr == seg_va:
                    win_va = set(range(t_va, t_va + 20))
                    assert win_tr.isdisjoint(win_va)
                    assert (t_tr + 20) not in win_va
                    assert (t_va + 20) not in win_tr
                else:
                    assert abs(t_tr - t_va) >= cross_seg_min_gap


def test_chronology_requires_target_column() -> None:
    df = _make_synthetic_days(list(range(30)), seed=1)
    no_target = df.drop(columns="target")
    with pytest.raises(ValueError):
        infer_segments(no_target)
    with pytest.raises(ValueError):
        overlap_matrix(no_target)


@pytest.mark.parametrize("block", [None, 25])
def test_block_kfold_no_window_overlap_single_segment(block: int | None) -> None:
    df = _make_synthetic_days(list(range(140)), seed=2)
    seg = infer_segments(df)
    assert seg["segment"].nunique() == 1

    splits = list(block_kfold(df["TS"], seg, n_splits=4, block=block, purge=20, seed=3))
    _assert_no_window_overlap(df, splits, seg)

    val_counts = sum(va.astype(int) for _, va in splits)
    assert (val_counts == 1).all()


def test_walk_forward_no_window_overlap_single_segment() -> None:
    df = _make_synthetic_days(list(range(140)), seed=4)
    seg = infer_segments(df)
    splits = list(walk_forward(df["TS"], seg, n_splits=4, min_train=0.4, purge=20))
    _assert_no_window_overlap(df, splits, seg)

    for tr, va in splits:
        tr_days = set(df.loc[tr, "true_day"])
        va_days = set(df.loc[va, "true_day"])
        for t_tr in tr_days:
            for t_va in va_days:
                assert t_tr + 20 < t_va


@pytest.mark.parametrize("block", [None, 20])
def test_block_kfold_with_gaps_and_single_day_segments(block: int | None) -> None:
    # Two long segments (len 70 and len 80) plus two isolated single-day segments separated by gaps.
    keep_days = list(range(0, 70)) + [71] + list(range(73, 153)) + [156]
    df = _make_synthetic_days(keep_days, seed=5)
    seg = infer_segments(df)
    over = overlap_matrix(df)

    sizes = sorted(seg.groupby("segment").size().tolist())
    assert sizes == [1, 1, 70, 80]

    splits = list(block_kfold(df["TS"], seg, n_splits=3, block=block, purge=20, seed=6, overlap=over))
    _assert_no_window_overlap(df, splits, seg, cross_seg_min_gap=16)

    single_days = set(df.loc[df["true_day"].isin([71, 156]), "TS"])
    for _, va in splits:
        assert single_days.isdisjoint(set(df.loc[va, "TS"]))


def test_walk_forward_with_gaps_and_single_day_segments() -> None:
    keep_days = list(range(0, 70)) + [71] + list(range(73, 153)) + [156]
    df = _make_synthetic_days(keep_days, seed=7, grow_universe=True)
    seg = infer_segments(df)
    over = overlap_matrix(df)

    splits = list(walk_forward(df["TS"], seg, n_splits=4, min_train=0.4, purge=20, overlap=over))
    _assert_no_window_overlap(df, splits, seg, cross_seg_min_gap=16)

    # Universe grows chronologically, so _chronological_segments orders the earlier segment first.
    for tr, va in splits:
        for t_tr in set(df.loc[tr, "true_day"]):
            for t_va in set(df.loc[va, "true_day"]):
                assert t_tr + 20 < t_va


def test_walk_forward_with_constant_universe_across_gap_respects_overlap() -> None:
    # Earlier segment is shorter (70) than later segment (80) with identical universe size,
    # so default segment ordering puts the longer segment first; overlap must still guard <=15 days.
    keep_days = list(range(0, 70)) + [71] + list(range(73, 153))
    df = _make_synthetic_days(keep_days, seed=8, grow_universe=False)
    seg = infer_segments(df)
    over = overlap_matrix(df)

    splits = list(walk_forward(df["TS"], seg, n_splits=3, min_train=0.4, purge=20, overlap=over))
    _assert_no_window_overlap(df, splits, seg, cross_seg_min_gap=16)


def test_single_day_only_dataset() -> None:
    df = _make_synthetic_days([42], seed=9)
    seg = infer_segments(df)
    over = overlap_matrix(df)
    assert len(seg) == 1
    assert seg.iloc[0]["segment"] == 0
    assert seg.iloc[0]["position"] == 0
    assert over.shape == (1, 1)
    assert not bool(over.iloc[0, 0])
    with pytest.raises(ValueError):
        list(walk_forward(df["TS"], seg, n_splits=2))


def test_shuffled_date_labels_preserve_window_safety() -> None:
    keep_days = list(range(0, 65)) + list(range(67, 137))
    df_a = _make_synthetic_days(keep_days, seed=10)
    # Relabel dates with a fresh random permutation and reshuffle rows.
    rng = np.random.default_rng(99)
    unique_ts = df_a["TS"].unique()
    relabel = dict(zip(unique_ts, [f"SHUF_{i:04d}" for i in rng.permutation(len(unique_ts))]))
    df_b = df_a.assign(TS=df_a["TS"].map(relabel)).sample(frac=1.0, random_state=99).reset_index(drop=True)

    for df in (df_a, df_b):
        seg = infer_segments(df)
        over = overlap_matrix(df)
        _assert_no_window_overlap(
            df,
            list(block_kfold(df["TS"], seg, n_splits=3, block=None, purge=20, overlap=over)),
            seg,
            cross_seg_min_gap=16,
        )
        _assert_no_window_overlap(
            df,
            list(walk_forward(df["TS"], seg, n_splits=3, min_train=0.4, purge=20, overlap=over)),
            seg,
            cross_seg_min_gap=16,
        )
