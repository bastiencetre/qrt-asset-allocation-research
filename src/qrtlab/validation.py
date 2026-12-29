"""Cross-validation protocols. Every splitter yields (train_mask, valid_mask) over the rows."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

WINDOW = 20  # length of the feature history, hence of the purge
MIN_SEGMENT = 60  # shorter segments stay in training only

Split = tuple[np.ndarray, np.ndarray]


def row_kfold(ts: pd.Series, n_splits: int = 8, seed: int = 0) -> Iterator[Split]:
    """Naive K-fold on rows: the same date sits on both sides. Kept as a negative control."""
    for tr, va in KFold(n_splits, shuffle=True, random_state=seed).split(ts):
        mask = np.zeros(len(ts), bool)
        mask[va] = True
        yield ~mask, mask


def date_kfold(ts: pd.Series, n_splits: int = 8, seed: int = 0) -> Iterator[Split]:
    """Official notebook protocol: shuffled K-fold on dates."""
    dates = ts.unique()
    for _, va in KFold(n_splits, shuffle=True, random_state=seed).split(dates):
        mask = ts.isin(dates[va]).to_numpy()
        yield ~mask, mask


def _purge(segments: pd.DataFrame, valid: np.ndarray, purge: int) -> np.ndarray:
    """Dates allowed in training: not in validation, nor within `purge` days of it."""
    keep = ~valid
    if purge:
        for _, idx in segments.groupby("segment").indices.items():
            pos, val = segments["position"].to_numpy()[idx], valid[idx]
            if val.any():
                vpos = np.sort(pos[val])
                j = np.searchsorted(vpos, pos)
                left = np.abs(pos - vpos[np.clip(j - 1, 0, len(vpos) - 1)])
                right = np.abs(pos - vpos[np.clip(j, 0, len(vpos) - 1)])
                keep[idx] &= np.minimum(left, right) > purge
    return keep


def _touches(dates: pd.Series, valid: np.ndarray, overlap: pd.DataFrame | None) -> np.ndarray:
    """Dates whose window overlaps a validation date, across segments included."""
    if overlap is None:
        return np.zeros(len(dates), bool)
    return overlap.loc[dates, dates[valid]].to_numpy().any(axis=1)


def block_kfold(
    ts: pd.Series,
    segments: pd.DataFrame,
    n_splits: int = 8,
    block: int | None = None,
    purge: int = WINDOW,
    seed: int = 0,
    overlap: pd.DataFrame | None = None,
) -> Iterator[Split]:
    """K-fold on blocks of consecutive days, with a purge on both sides.

    `block=None` gives one contiguous block per fold. Otherwise blocks of `block` days are assigned
    at random to the folds, which keeps every fold spread over the whole sample.
    """
    seg = segments.reset_index(drop=True)
    long = seg.groupby("segment")["TS"].transform("size").to_numpy() >= MIN_SEGMENT
    fold = np.full(len(seg), -1)
    rank = np.cumsum(long) - 1
    if block is None:
        fold[long] = rank[long] * n_splits // long.sum()
    else:
        ids = seg["segment"].to_numpy() * 10**6 + seg["position"].to_numpy() // block
        unique = np.unique(ids[long])
        assigned = np.random.default_rng(seed).permutation(len(unique)) % n_splits
        fold[long] = assigned[np.searchsorted(unique, ids[long])]
    for k in range(n_splits):
        valid = fold == k
        train = _purge(seg, valid, purge) & ~_touches(seg["TS"], valid, overlap)
        yield ts.isin(seg["TS"][train]).to_numpy(), ts.isin(seg["TS"][valid]).to_numpy()


def walk_forward(
    ts: pd.Series,
    segments: pd.DataFrame,
    n_splits: int = 5,
    min_train: float = 0.4,
    purge: int = WINDOW,
    overlap: pd.DataFrame | None = None,
    segment_order: list[int] | None = None,
) -> Iterator[Split]:
    """Expanding window: train on the past, validate on the next block.

    Long segments are ordered by the size of their universe, which grows inside the longest one. The
    order between segments is thus an assumption, unlike the order inside a segment.
    """
    chosen = segment_order or _chronological_segments(ts, segments)
    order = segments[segments["segment"].isin(chosen)]
    rank = {s: r for r, s in enumerate(chosen)}
    order = order.assign(r=order["segment"].map(rank)).sort_values(["r", "position"])
    dates = order["TS"].to_numpy()
    edges = np.linspace(int(min_train * len(dates)), len(dates), n_splits + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        if a <= purge:
            raise ValueError("min_train is too small for the purge")
        past, valid = pd.Series(dates[: a - purge]), dates[a:b]
        if overlap is not None:
            past = past[~overlap.loc[past, valid].to_numpy().any(axis=1)]
        yield ts.isin(past).to_numpy(), ts.isin(valid).to_numpy()


def _chronological_segments(ts: pd.Series, segments: pd.DataFrame) -> list[int]:
    size = segments.assign(n=segments["TS"].map(ts.value_counts()))
    grouped = size.groupby("segment")["n"]
    long = grouped.size() >= MIN_SEGMENT
    return grouped.median()[long].sort_values(kind="stable").index.tolist()
