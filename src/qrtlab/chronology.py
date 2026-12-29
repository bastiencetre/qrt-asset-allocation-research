"""Diagnostic of window overlap between anonymised training dates.

The 20-day history of day t+1 contains 19 of the 20 days of day t. Comparing the (date, lag,
allocation) blocks therefore reveals which shuffled dates are neighbours, with no assumption on the
labels DATE_xxxx. This is used for ONE purpose: building validation folds that do not share history.

Policy: training data only. The functions require the `target` column so that they cannot be run on
the test set by accident, and the recovered order must never be used as a model feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RET


def return_cube(df: pd.DataFrame, allocations: list[str] | None = None):
    """Array (date, lag, allocation), with RET_1 at lag index 0, and the date index."""
    wide = df.pivot(index="TS", columns="ALLOCATION", values=RET)
    allocations = allocations or sorted(df["ALLOCATION"].unique())
    cube = np.stack([wide[r].reindex(columns=allocations).to_numpy() for r in RET], axis=1)
    return cube.astype(np.float32), wide.index.to_numpy()


def masked_cosine(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cosine similarity between all pairs of rows, restricted to jointly observed entries."""
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
    mx, my = (~np.isnan(x)).astype(np.float32), (~np.isnan(y)).astype(np.float32)
    x, y = np.nan_to_num(x), np.nan_to_num(y)
    return (x @ y.T) / np.sqrt((x**2 @ my.T) * (mx @ (y**2).T) + 1e-30)


def shift_similarity(cube_a: np.ndarray, cube_b: np.ndarray, shift: int) -> np.ndarray:
    """Entry (i, j) is high when date j of `b` is `shift` trading days after date i of `a`."""
    n_lags = cube_a.shape[1]
    return masked_cosine(cube_a[:, : n_lags - shift], cube_b[:, shift:])


def overlap_matrix(train: pd.DataFrame, threshold: float = 0.5, max_shift: int = 15) -> pd.DataFrame:
    """Pairs of dates whose windows overlap in either direction, whatever their segment.

    Catches neighbours that chaining missed (gap between segments, isolated dates). Shifts above 15 are
    ignored: fewer than five common days do not separate an overlap from chance.
    """
    if "target" not in train:
        raise ValueError("training data only: the chronology of the test set must not be inferred")
    cube, dates = return_cube(train)
    found = np.zeros((len(dates), len(dates)), bool)
    for shift in range(1, max_shift + 1):
        found |= shift_similarity(cube, cube, shift) > threshold
    found |= found.T
    np.fill_diagonal(found, False)
    return pd.DataFrame(found, index=dates, columns=dates)


def infer_segments(train: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Chain dates whose one-day-shifted windows are mutual best matches above `threshold`.

    Returns TS, segment (0 = longest) and position (trading-day rank inside the segment). The order
    and the gaps BETWEEN segments are unknown.
    """
    if "target" not in train:
        raise ValueError("training data only: the chronology of the test set must not be inferred")
    cube, dates = return_cube(train)
    sim = shift_similarity(cube, cube, 1)
    np.fill_diagonal(sim, -1)
    successor, predecessor = sim.argmax(1), sim.argmax(0)
    linked = (predecessor[successor] == np.arange(len(sim))) & (sim.max(1) > threshold)
    nxt = {i: int(successor[i]) for i in np.flatnonzero(linked)}
    chains, seen = [], set()
    for start in sorted(set(range(len(sim))) - set(nxt.values())):
        chain = [start]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        chains.append(chain)
        seen.update(chain)
    if len(seen) != len(sim):
        raise RuntimeError("cyclic chain found: raise the threshold")
    chains.sort(key=len, reverse=True)
    return pd.DataFrame(
        [(dates[i], s, p) for s, chain in enumerate(chains) for p, i in enumerate(chain)],
        columns=["TS", "segment", "position"],
    )
