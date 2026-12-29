"""Per-allocation linear models on lagged factors. Everything is fitted on training dates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RET
from .experiment import trailing_vol


def _wide(d: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    return d.assign(v=values).pivot(index="TS", columns="ALLOCATION", values="v")


def _ridge_by_allocation(f_tr: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """One ridge per column of y, ignoring missing targets. Returns (features, allocations)."""
    beta = np.zeros((f_tr.shape[1], y.shape[1]))
    for j in range(y.shape[1]):
        ok = ~np.isnan(y[:, j])
        if ok.sum() > 50:
            f = f_tr[ok]
            beta[:, j] = np.linalg.solve(f.T @ f + alpha * np.eye(f.shape[1]), f.T @ y[ok, j])
    return beta


def factor_leadlag(train: pd.DataFrame, rows: pd.DataFrame, n_factors: int = 10, alpha: float = 500) -> np.ndarray:
    """Predict the scaled target from the principal components of yesterday's scaled returns."""
    def z(d):
        return (d["RET_1"] / trailing_vol(d)).clip(-5, 5)

    x, y = _wide(train, z(train)).fillna(0), _wide(train, (train["target"] / trailing_vol(train)).clip(-5, 5))
    _, _, vt = np.linalg.svd(x.to_numpy(), full_matrices=False)
    load = vt[:n_factors].T
    f = x.to_numpy() @ load
    scale = f.std(axis=0)
    scale[scale < 1e-12] = 1.0  # a constant factor carries no information
    beta = _ridge_by_allocation(f / scale, y.to_numpy(), alpha)
    x_new = _wide(rows, z(rows)).reindex(columns=x.columns).fillna(0)
    pred = pd.DataFrame(x_new.to_numpy() @ load / scale @ beta, index=x_new.index, columns=x.columns)
    return _lookup(pred, rows)


def factor_leadlag_by_group(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """`factor_leadlag` fitted separately in each group."""
    out = np.zeros(len(rows))
    for g in train["GROUP"].unique():
        j = (rows["GROUP"] == g).to_numpy()
        if j.any():
            out[j] = factor_leadlag(train[train["GROUP"] == g], rows[j])
    return out


def own_memory(train: pd.DataFrame, rows: pd.DataFrame, alpha: float = 500) -> np.ndarray:
    """One ridge per allocation on its five last scaled returns."""
    vol_tr, vol, score = trailing_vol(train), trailing_vol(rows), np.zeros(len(rows))
    cols = RET[:5]
    x_tr = train[cols].div(vol_tr, axis=0).clip(-5, 5).fillna(0).to_numpy()
    y_tr = (train["target"] / vol_tr).clip(-5, 5).to_numpy()
    x_va = rows[cols].div(vol, axis=0).clip(-5, 5).fillna(0).to_numpy()
    where = train.groupby("ALLOCATION").indices
    for a, i in rows.groupby("ALLOCATION").indices.items():
        if a in where:
            j = where[a][~np.isnan(y_tr[where[a]])]
            score[i] = x_va[i] @ np.linalg.solve(x_tr[j].T @ x_tr[j] + alpha * np.eye(5), x_tr[j].T @ y_tr[j])
    return score


def _lookup(pred: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    i, j = pred.index.get_indexer(rows["TS"]), pred.columns.get_indexer(rows["ALLOCATION"])
    return np.where(j >= 0, pred.to_numpy()[i, j], 0.0)
