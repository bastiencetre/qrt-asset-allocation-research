"""Trading costs from the information of a single row: no order between dates is needed."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import RET

WINDOW = 15  # lags used at each offset, so that six offsets fit in the 20-day history


def inputs_at(d: pd.DataFrame, offset: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Four return inputs and the volatility as they stood `offset` days before the row was observed."""
    if not 0 <= offset <= len(RET) - WINDOW:
        raise ValueError(f"offset must lie in [0, {len(RET) - WINDOW}]")
    r = d[RET[offset:offset + WINDOW]]
    vol = r.std(axis=1).clip(lower=1e-6)
    z1 = (r.iloc[:, 0] / vol).clip(-5, 5)
    x = pd.DataFrame({"Z_1": z1, "Z_2_5": r.iloc[:, 1:5].mean(axis=1) / vol, "Z_6_15": r.iloc[:, 5:].mean(axis=1) / vol,
                      "DATE_Z_1": z1.groupby(d["TS"]).transform("mean")})
    return x.fillna(0.0), vol.to_numpy()


def units_traded(now: np.ndarray, before: np.ndarray, turnover: np.ndarray) -> np.ndarray:
    """Upper bound on the exposure traded in a day: |p_t w_t - p_(t-1) w_(t-1)| <= |p_t| T + |p_t - p_(t-1)|.

    It holds when T is the turnover of that day. With the 20-day median of the data it is only an estimate.
    """
    return np.abs(now) * turnover + np.abs(now - before)


def daily_book(now, before, turnover, returns, dates) -> pd.DataFrame:
    """Gross return (bp) and units traded per allocation, averaged over the allocations of each date."""
    g = pd.DataFrame({"gross": 1e4 * now * returns, "units": units_traded(now, before, turnover), "held": np.abs(now)})
    return g.groupby(np.asarray(dates)).mean()


def net_summary(book: pd.DataFrame, cost: float) -> dict[str, float]:
    """Mean daily net return at `cost` bp per unit traded, with the one-sided p-value of a positive mean."""
    net = book["gross"] - cost * book["units"]
    n, sd = len(net), net.std()
    if sd == 0:
        return {"net_bp": float(net.mean()), "se": 0.0, "p_positive": 1.0, "sharpe": 0.0}
    se = sd / np.sqrt(n)
    return {"net_bp": float(net.mean()), "se": float(se), "p_positive": float(stats.t.sf(net.mean() / se, n - 1)),
            "sharpe": float(net.mean() / sd * np.sqrt(252))}


def break_even(book: pd.DataFrame, n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    """Cost per unit that cancels the gross return, with a 95% interval from a bootstrap over dates."""
    g, u = book["gross"].to_numpy(), book["units"].to_numpy()
    if u.sum() == 0:
        return {"bp": 0.0, "low": 0.0, "high": 0.0}
    i = np.random.default_rng(seed).integers(len(g), size=(n_boot, len(g)))
    ratio = g[i].sum(1) / np.maximum(u[i].sum(1), 1e-12)
    return {"bp": float(g.sum() / u.sum()), "low": float(np.quantile(ratio, .025)), "high": float(np.quantile(ratio, .975))}
