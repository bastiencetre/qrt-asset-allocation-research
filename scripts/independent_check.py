"""Second implementation, written from docs/SPECIFICATION.md alone. Shares no code with qrtlab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Import sklearn before lightgbm (OpenMP compatibility requirement).
import sklearn  # noqa: F401
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb


RET_COLS = [f"RET_{k}" for k in range(1, 21)]
VOL_COLS = [f"SIGNED_VOLUME_{k}" for k in range(1, 21)]
ROLL_HORIZONS = (3, 5, 10, 15, 20)


def _nanmean_rows(arr: np.ndarray) -> np.ndarray:
    """Row-wise mean ignoring NaN, returning NaN for all-NaN rows."""
    mask = np.isfinite(arr)
    counts = mask.sum(axis=1)
    sums = np.where(mask, arr, 0.0).sum(axis=1)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    valid = counts > 0
    out[valid] = sums[valid] / counts[valid]
    return out


def _nanstd_rows_ddof1(arr: np.ndarray) -> np.ndarray:
    """Row-wise sample std (ddof=1) ignoring NaN, returning NaN when count < 2."""
    mask = np.isfinite(arr)
    counts = mask.sum(axis=1)
    means = _nanmean_rows(arr)
    diff = np.where(mask, arr - means[:, None], 0.0)
    ss = (diff * diff).sum(axis=1)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    valid = counts >= 2
    out[valid] = np.sqrt(ss[valid] / (counts[valid] - 1))
    return out


def _group_nanmean(values: np.ndarray, group_idx: np.ndarray, n_groups: int) -> np.ndarray:
    """Mean of values per group ignoring NaN, mapped back to each row."""
    valid = np.isfinite(values)
    g_valid = group_idx[valid]
    v_valid = values[valid]
    sums = np.bincount(g_valid, weights=v_valid, minlength=n_groups)
    cnts = np.bincount(g_valid, minlength=n_groups)
    g_mean = np.full(n_groups, np.nan, dtype=np.float64)
    ok = cnts > 0
    g_mean[ok] = sums[ok] / cnts[ok]
    return g_mean[group_idx]


def build_date_order_and_overlap(
    ts_idx: np.ndarray,
    alloc_idx: np.ndarray,
    ret_mat: np.ndarray,
    ts_labels: np.ndarray,
    n_dates: int,
    n_alloc: int,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Section 1: compute sim_1, overlap matrix, and ordered segments."""
    # Cube C[date, lag, allocation], lag 0 = RET_1, NaN when absent.
    cube = np.full((n_dates, 20, n_alloc), np.nan, dtype=np.float64)
    cube[ts_idx, :, alloc_idx] = ret_mat

    overlap = np.zeros((n_dates, n_dates), dtype=bool)
    sim_1: np.ndarray | None = None

    for s in range(1, 16):
        x = cube[:, : 20 - s, :].reshape(n_dates, -1)
        y = cube[:, s:, :].reshape(n_dates, -1)

        mx = np.isfinite(x)
        my = np.isfinite(y)
        x0 = np.where(mx, x, 0.0)
        y0 = np.where(my, y, 0.0)
        mx_f = mx.astype(np.float64)
        my_f = my.astype(np.float64)

        dot = x0 @ y0.T
        nx2 = (x0 * x0) @ my_f.T
        ny2 = mx_f @ (y0 * y0).T
        denom = np.sqrt(np.maximum(nx2 * ny2, 0.0))

        sim = np.zeros((n_dates, n_dates), dtype=np.float64)
        valid = denom > 0.0
        sim[valid] = dot[valid] / denom[valid]
        np.fill_diagonal(sim, -np.inf)

        if s == 1:
            sim_1 = sim

        gt = sim > 0.5
        overlap |= gt | gt.T

    np.fill_diagonal(overlap, False)
    assert sim_1 is not None

    # Mutual argmax links with sim_1 > 0.5 (diagonal already -inf).
    best_next = np.argmax(sim_1, axis=1)
    best_prev = np.argmax(sim_1, axis=0)

    next_node = np.full(n_dates, -1, dtype=np.int64)
    prev_node = np.full(n_dates, -1, dtype=np.int64)
    for i in range(n_dates):
        j = int(best_next[i])
        if j != i and int(best_prev[j]) == i and sim_1[i, j] > 0.5:
            next_node[i] = j
            prev_node[j] = i

    # Extract chains starting from nodes with no predecessor.
    visited = np.zeros(n_dates, dtype=bool)
    raw_segments: list[list[int]] = []

    for start in range(n_dates):
        if prev_node[start] == -1 and not visited[start]:
            chain = []
            cur = start
            while cur != -1 and not visited[cur]:
                visited[cur] = True
                chain.append(cur)
                cur = int(next_node[cur])
            raw_segments.append(chain)

    # Break any remaining pure directed cycles at their weakest sim_1 edge.
    for node in range(n_dates):
        if not visited[node]:
            cycle = []
            cur = node
            while not visited[cur]:
                visited[cur] = True
                cycle.append(cur)
                cur = int(next_node[cur])
            # Find weakest edge u -> next_node[u] in cycle
            weakest_idx = int(
                np.argmin([sim_1[u, next_node[u]] for u in cycle])
            )
            cut_pos = (weakest_idx + 1) % len(cycle)
            chain = cycle[cut_pos:] + cycle[:cut_pos]
            raw_segments.append(chain)

    # Sort segments from longest to shortest; deterministic tie-break by first TS label.
    raw_segments.sort(key=lambda seg: (-len(seg), str(ts_labels[seg[0]])))
    segments = [np.asarray(seg, dtype=np.int64) for seg in raw_segments]

    date_to_seg = np.empty(n_dates, dtype=np.int64)
    date_to_pos = np.empty(n_dates, dtype=np.int64)
    for sid, seg in enumerate(segments):
        date_to_seg[seg] = sid
        date_to_pos[seg] = np.arange(len(seg), dtype=np.int64)

    return segments, overlap, date_to_seg, date_to_pos


def make_folds_blocks(
    segments: list[np.ndarray],
    overlap: np.ndarray,
    date_to_seg: np.ndarray,
    date_to_pos: np.ndarray,
    n_dates: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Section 2: protocol blocks."""
    long_segs = [seg for seg in segments if len(seg) >= 60]
    if not long_segs:
        return []

    long_dates = np.concatenate(long_segs)
    n = len(long_dates)
    ranks = np.arange(n, dtype=np.int64)
    fold_ids = (8 * ranks) // n

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(8):
        val_dates = long_dates[fold_ids == f]
        if len(val_dates) == 0:
            continue

        exclude = np.zeros(n_dates, dtype=bool)
        exclude[val_dates] = True

        # Exclude dates of the same segment at <= 20 days from any validation date.
        for v in val_dates:
            sid = int(date_to_seg[v])
            pos = int(date_to_pos[v])
            seg = segments[sid]
            lo = max(0, pos - 20)
            hi = min(len(seg), pos + 21)
            exclude[seg[lo:hi]] = True

        # Exclude dates with Overlap with any validation date.
        exclude |= overlap[:, val_dates].any(axis=1)

        train_dates = np.flatnonzero(~exclude)
        folds.append((train_dates, val_dates))
    return folds


def make_folds_walk_forward(
    segments: list[np.ndarray],
    overlap: np.ndarray,
    rows_per_date: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Section 2: protocol walk_forward."""
    long_seg_ids = [sid for sid, seg in enumerate(segments) if len(seg) >= 60]
    if not long_seg_ids:
        return []

    long_seg_ids.sort(
        key=lambda sid: (float(np.median(rows_per_date[segments[sid]])), sid)
    )
    wf_dates = np.concatenate([segments[sid] for sid in long_seg_ids])
    n = len(wf_dates)
    edges = np.linspace(int(0.4 * n), n, 6).astype(int)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(5):
        val_dates = wf_dates[edges[k] : edges[k + 1]]
        if len(val_dates) == 0:
            continue
        train_end = max(0, int(edges[k]) - 20)
        cand_train = wf_dates[:train_end]
        if len(cand_train) > 0:
            has_ov = overlap[cand_train][:, val_dates].any(axis=1)
            train_dates = cand_train[~has_ov]
        else:
            train_dates = np.empty(0, dtype=np.int64)
        folds.append((train_dates, val_dates))
    return folds


def build_features(
    ret_mat: np.ndarray,
    vol_mat: np.ndarray,
    turnover: np.ndarray,
    ts_idx: np.ndarray,
    n_dates: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Section 3: build 53 base features, 53 scaled features, and vol."""
    n_rows = ret_mat.shape[0]
    row_means = []
    ts_row_means = []
    for h in ROLL_HORIZONS:
        rm = _nanmean_rows(ret_mat[:, :h])
        ts_rm = _group_nanmean(rm, ts_idx, n_dates)
        row_means.append(rm)
        ts_row_means.append(ts_rm)

    ret_std = _nanstd_rows_ddof1(ret_mat)
    ts_ret_std = _group_nanmean(ret_std, ts_idx, n_dates)
    vol = np.where(np.isfinite(ret_std), np.maximum(ret_std, 1e-6), 1e-6)

    # Order: 20 returns (0:20), 20 volumes (20:40), turnover (40),
    # 5 row means (41:46), 5 TS means (46:51), ret_std (51), ts_ret_std (52).
    x_base = np.empty((n_rows, 53), dtype=np.float64)
    x_base[:, 0:20] = ret_mat
    x_base[:, 20:40] = vol_mat
    x_base[:, 40] = turnover
    for idx in range(5):
        x_base[:, 41 + idx] = row_means[idx]
        x_base[:, 46 + idx] = ts_row_means[idx]
    x_base[:, 51] = ret_std
    x_base[:, 52] = ts_ret_std

    x_scaled = x_base.copy()
    x_scaled[:, 0:20] = x_base[:, 0:20] / vol[:, None]
    x_scaled[:, 41:46] = x_base[:, 41:46] / vol[:, None]

    return x_base, x_scaled, vol


def encode_allocation_history(
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    alloc_idx: np.ndarray,
    ts_idx: np.ndarray,
    zy: np.ndarray,
    z1_zy: np.ndarray,
    n_alloc: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Section 4: compute drift and persistence for train (5-fold OOF over dates) and val."""
    tr_alloc = alloc_idx[train_rows]
    tr_ts = ts_idx[train_rows]
    tr_zy = zy[train_rows]
    tr_z1zy = z1_zy[train_rows]

    valid_zy = np.isfinite(tr_zy)
    valid_z1zy = np.isfinite(tr_z1zy)
    tr_zy_clean = np.where(valid_zy, tr_zy, 0.0)
    tr_z1zy_clean = np.where(valid_z1zy, tr_z1zy, 0.0)

    total_sum_zy = np.bincount(tr_alloc, weights=tr_zy_clean, minlength=n_alloc)
    total_cnt_zy = np.bincount(tr_alloc, weights=valid_zy.astype(np.float64), minlength=n_alloc)
    total_sum_z1zy = np.bincount(tr_alloc, weights=tr_z1zy_clean, minlength=n_alloc)
    total_cnt_z1zy = np.bincount(tr_alloc, weights=valid_z1zy.astype(np.float64), minlength=n_alloc)

    # Validation uses full training set as reference; unseen -> 0 / 500 = 0.0.
    val_drift_map = total_sum_zy / (total_cnt_zy + 500.0)
    val_pers_map = total_sum_z1zy / (total_cnt_z1zy + 500.0)
    va_alloc = alloc_idx[val_rows]
    val_hist = np.column_stack((val_drift_map[va_alloc], val_pers_map[va_alloc]))

    # Training rows encoded by 5-fold random split over unique training dates.
    train_hist = np.zeros((len(train_rows), 2), dtype=np.float64)
    uniq_dates = np.unique(tr_ts)
    if len(uniq_dates) >= 2:
        n_parts = min(5, len(uniq_dates))
        rng = np.random.default_rng(seed)
        perm_dates = rng.permutation(uniq_dates)
        date_parts = np.array_split(perm_dates, n_parts)

        # Map each date to its part index.
        max_ts = int(uniq_dates.max()) + 1
        date_to_part = np.full(max_ts, -1, dtype=np.int64)
        for p_idx, d_arr in enumerate(date_parts):
            date_to_part[d_arr] = p_idx
        row_part = date_to_part[tr_ts]

        for p_idx in range(n_parts):
            in_part = row_part == p_idx
            p_alloc = tr_alloc[in_part]
            p_sum_zy = np.bincount(p_alloc, weights=tr_zy_clean[in_part], minlength=n_alloc)
            p_cnt_zy = np.bincount(
                p_alloc, weights=valid_zy[in_part].astype(np.float64), minlength=n_alloc
            )
            p_sum_z1zy = np.bincount(p_alloc, weights=tr_z1zy_clean[in_part], minlength=n_alloc)
            p_cnt_z1zy = np.bincount(
                p_alloc, weights=valid_z1zy[in_part].astype(np.float64), minlength=n_alloc
            )

            ref_drift = (total_sum_zy - p_sum_zy) / (total_cnt_zy - p_cnt_zy + 500.0)
            ref_pers = (total_sum_z1zy - p_sum_z1zy) / (total_cnt_z1zy - p_cnt_z1zy + 500.0)
            train_hist[in_part, 0] = ref_drift[p_alloc]
            train_hist[in_part, 1] = ref_pers[p_alloc]

    return train_hist, val_hist


def fit_and_score_fold(
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    x_base: np.ndarray,
    x_scaled: np.ndarray,
    target: np.ndarray,
    alloc_idx: np.ndarray,
    ts_idx: np.ndarray,
    zy: np.ndarray,
    z1_zy: np.ndarray,
    n_alloc: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Section 5: fit benchmark, M1, M2, M3 and compute ensemble on validation fold."""
    y_tr = target[train_rows]
    y_tr_bin = (y_tr > 0.0).astype(np.int32)

    train_hist, val_hist = encode_allocation_history(
        train_rows=train_rows,
        val_rows=val_rows,
        alloc_idx=alloc_idx,
        ts_idx=ts_idx,
        zy=zy,
        z1_zy=z1_zy,
        n_alloc=n_alloc,
        seed=42,
    )

    x_tr_bm = x_base[train_rows]
    x_va_bm = x_base[val_rows]

    x_tr_lgb = np.hstack((x_tr_bm, train_hist))
    x_va_lgb = np.hstack((x_va_bm, val_hist))

    lgb_common = dict(
        learning_rate=0.01,
        max_depth=3,
        n_estimators=500,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )

    # Benchmark: M1 without section 4 features.
    bm_model = lgb.LGBMRegressor(objective="regression", **lgb_common)
    bm_model.fit(x_tr_bm, y_tr)
    score_bm = bm_model.predict(x_va_bm).astype(np.float64)

    # M1: LightGBM regression, squared error on target, features 3 + 4.
    m1_model = lgb.LGBMRegressor(objective="regression", **lgb_common)
    m1_model.fit(x_tr_lgb, y_tr)
    score_m1 = m1_model.predict(x_va_lgb).astype(np.float64)

    # M2: LightGBM binary on target > 0, score = p - 0.5.
    if np.unique(y_tr_bin).size < 2:
        score_m2 = np.full(len(val_rows), float(y_tr_bin[0]) - 0.5, dtype=np.float64)
    else:
        m2_model = lgb.LGBMClassifier(objective="binary", **lgb_common)
        m2_model.fit(x_tr_lgb, y_tr_bin)
        score_m2 = m2_model.predict_proba(x_va_lgb)[:, 1].astype(np.float64) - 0.5

    # M3: LogisticRegression(alpha=1000, max_iter=500) on scaled + 4, NaN->0, standardised.
    x_tr_m3 = np.nan_to_num(np.hstack((x_scaled[train_rows], train_hist)), nan=0.0)
    x_va_m3 = np.nan_to_num(np.hstack((x_scaled[val_rows], val_hist)), nan=0.0)
    scaler = StandardScaler()
    x_tr_m3_std = scaler.fit_transform(x_tr_m3)
    x_va_m3_std = scaler.transform(x_va_m3)

    if np.unique(y_tr_bin).size < 2:
        score_m3 = np.full(len(val_rows), 1.0 if y_tr_bin[0] == 1 else -1.0, dtype=np.float64)
    else:
        m3_model = LogisticRegression(alpha=1000, max_iter=500)
        m3_model.fit(x_tr_m3_std, y_tr_bin)
        score_m3 = m3_model.decision_function(x_va_m3_std).astype(np.float64)

    # Ensemble: sum over M1, M2, M3 of score / std(score over validation fold).
    score_ens = np.zeros(len(val_rows), dtype=np.float64)
    for sc in (score_m1, score_m2, score_m3):
        sd = float(np.std(sc, ddof=0))
        if sd > 0.0:
            score_ens += sc / sd

    return score_bm, score_m1, score_m2, score_m3, score_ens


def evaluate_protocol(
    protocol_name: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    row_ids: np.ndarray,
    ts_idx: np.ndarray,
    alloc_idx: np.ndarray,
    x_base: np.ndarray,
    x_scaled: np.ndarray,
    target: np.ndarray,
    zy: np.ndarray,
    z1_zy: np.ndarray,
    n_dates: int,
    n_alloc: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all folds for one protocol and compute scores DataFrame + summary metrics."""
    rows_list: list[np.ndarray] = []
    bm_list: list[np.ndarray] = []
    m1_list: list[np.ndarray] = []
    m2_list: list[np.ndarray] = []
    m3_list: list[np.ndarray] = []
    ens_list: list[np.ndarray] = []

    for train_dates, val_dates in folds:
        if len(train_dates) == 0 or len(val_dates) == 0:
            continue
        in_train = np.zeros(n_dates, dtype=bool)
        in_train[train_dates] = True
        in_val = np.zeros(n_dates, dtype=bool)
        in_val[val_dates] = True

        train_rows = np.flatnonzero(in_train[ts_idx])
        val_rows = np.flatnonzero(in_val[ts_idx])
        if len(train_rows) == 0 or len(val_rows) == 0:
            continue

        s_bm, s_m1, s_m2, s_m3, s_ens = fit_and_score_fold(
            train_rows=train_rows,
            val_rows=val_rows,
            x_base=x_base,
            x_scaled=x_scaled,
            target=target,
            alloc_idx=alloc_idx,
            ts_idx=ts_idx,
            zy=zy,
            z1_zy=z1_zy,
            n_alloc=n_alloc,
        )
        rows_list.append(val_rows)
        bm_list.append(s_bm)
        m1_list.append(s_m1)
        m2_list.append(s_m2)
        m3_list.append(s_m3)
        ens_list.append(s_ens)

    if not rows_list:
        empty_df = pd.DataFrame(
            columns=["ROW_ID", "protocol", "benchmark", "M1", "M2", "M3", "ensemble"]
        )
        return empty_df, {
            "n_rows": 0,
            "n_dates": 0,
            "accuracy": {k: None for k in ("benchmark", "M1", "M2", "M3", "ensemble")},
            "ensemble_minus_benchmark": None,
            "clustered_se": None,
        }

    scored_rows = np.concatenate(rows_list)
    s_bm = np.concatenate(bm_list)
    s_m1 = np.concatenate(m1_list)
    s_m2 = np.concatenate(m2_list)
    s_m3 = np.concatenate(m3_list)
    s_ens = np.concatenate(ens_list)

    scores_df = pd.DataFrame(
        {
            "ROW_ID": row_ids[scored_rows],
            "protocol": protocol_name,
            "benchmark": s_bm,
            "M1": s_m1,
            "M2": s_m2,
            "M3": s_m3,
            "ensemble": s_ens,
        }
    )

    y_pos = target[scored_rows] > 0.0
    c_bm = (s_bm > 0.0) == y_pos
    c_m1 = (s_m1 > 0.0) == y_pos
    c_m2 = (s_m2 > 0.0) == y_pos
    c_m3 = (s_m3 > 0.0) == y_pos
    c_ens = (s_ens > 0.0) == y_pos

    n_scored = int(len(scored_rows))
    scored_ts = ts_idx[scored_rows]
    uniq_ts, inv_ts = np.unique(scored_ts, return_inverse=True)
    n_groups = int(len(uniq_ts))

    acc_bm = float(c_bm.mean())
    acc_m1 = float(c_m1.mean())
    acc_m2 = float(c_m2.mean())
    acc_m3 = float(c_m3.mean())
    acc_ens = float(c_ens.mean())
    diff = acc_ens - acc_bm

    row_diff = c_ens.astype(np.float64) - c_bm.astype(np.float64)
    s_g = np.bincount(inv_ts, weights=row_diff, minlength=n_groups)
    n_g = np.bincount(inv_ts, minlength=n_groups).astype(np.float64)

    if n_groups > 1:
        clustered_se = float(
            np.sqrt((n_groups / (n_groups - 1.0)) * np.sum((s_g - n_g * diff) ** 2))
            / n_scored
        )
    else:
        clustered_se = None

    summary = {
        "n_rows": n_scored,
        "n_dates": n_groups,
        "accuracy": {
            "benchmark": acc_bm,
            "M1": acc_m1,
            "M2": acc_m2,
            "M3": acc_m3,
            "ensemble": acc_ens,
        },
        "ensemble_minus_benchmark": diff,
        "clustered_se": clustered_se,
    }
    return scores_df, summary


def run_pipeline(x_path: Path, y_path: Path, out_path: Path, summary_path: Path) -> dict[str, Any]:
    df_x = pd.read_csv(x_path)
    df_y = pd.read_csv(y_path)
    df = pd.merge(df_x, df_y[["ROW_ID", "target"]], on="ROW_ID", how="inner")

    row_ids = df["ROW_ID"].to_numpy()
    target = df["target"].to_numpy(dtype=np.float64)

    ts_labels, ts_idx = np.unique(df["TS"].to_numpy(), return_inverse=True)
    _, alloc_idx = np.unique(df["ALLOCATION"].to_numpy(), return_inverse=True)
    n_dates = len(ts_labels)
    n_alloc = int(alloc_idx.max()) + 1 if len(alloc_idx) > 0 else 0

    ret_mat = df[RET_COLS].to_numpy(dtype=np.float64)
    vol_mat = df[VOL_COLS].to_numpy(dtype=np.float64)
    turnover = df["MEDIAN_DAILY_TURNOVER"].to_numpy(dtype=np.float64)

    # Free DataFrames before heavy computations.
    del df, df_x, df_y

    # Section 1: Order of dates & overlap.
    segments, overlap, date_to_seg, date_to_pos = build_date_order_and_overlap(
        ts_idx=ts_idx,
        alloc_idx=alloc_idx,
        ret_mat=ret_mat,
        ts_labels=ts_labels,
        n_dates=n_dates,
        n_alloc=n_alloc,
    )

    # Section 2: Folds.
    rows_per_date = np.bincount(ts_idx, minlength=n_dates)
    folds_blocks = make_folds_blocks(
        segments=segments,
        overlap=overlap,
        date_to_seg=date_to_seg,
        date_to_pos=date_to_pos,
        n_dates=n_dates,
    )
    folds_wf = make_folds_walk_forward(
        segments=segments,
        overlap=overlap,
        rows_per_date=rows_per_date,
    )

    # Section 3: Features (53) + scaled variant + vol.
    x_base, x_scaled, vol = build_features(
        ret_mat=ret_mat,
        vol_mat=vol_mat,
        turnover=turnover,
        ts_idx=ts_idx,
        n_dates=n_dates,
    )

    # Section 4 precomputation: zy and z1 * zy.
    zy = np.clip(target / vol, -5.0, 5.0)
    z1 = np.clip(ret_mat[:, 0] / vol, -5.0, 5.0)
    z1_zy = z1 * zy

    del ret_mat, vol_mat, turnover, vol, z1

    # Section 5 & 6: Run protocols.
    scores_blocks, summary_blocks = evaluate_protocol(
        protocol_name="blocks",
        folds=folds_blocks,
        row_ids=row_ids,
        ts_idx=ts_idx,
        alloc_idx=alloc_idx,
        x_base=x_base,
        x_scaled=x_scaled,
        target=target,
        zy=zy,
        z1_zy=z1_zy,
        n_dates=n_dates,
        n_alloc=n_alloc,
    )
    scores_wf, summary_wf = evaluate_protocol(
        protocol_name="walk_forward",
        folds=folds_wf,
        row_ids=row_ids,
        ts_idx=ts_idx,
        alloc_idx=alloc_idx,
        x_base=x_base,
        x_scaled=x_scaled,
        target=target,
        zy=zy,
        z1_zy=z1_zy,
        n_dates=n_dates,
        n_alloc=n_alloc,
    )

    all_scores = pd.concat([scores_blocks, scores_wf], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_scores.to_csv(out_path, index=False)

    summary = {
        "segment_sizes": [int(len(seg)) for seg in segments],
        "protocols": {
            "blocks": summary_blocks,
            "walk_forward": summary_wf,
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Second implementation of docs/SPECIFICATION.md.")
    parser.add_argument("--x", type=Path, required=True, help="Input X.csv path.")
    parser.add_argument("--y", type=Path, required=True, help="Input Y.csv path.")
    parser.add_argument("--out", type=Path, required=True, help="Output scores.csv path.")
    parser.add_argument("--summary", type=Path, required=True, help="Output summary.json path.")
    args = parser.parse_args()

    summary = run_pipeline(args.x, args.y, args.out, args.summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
