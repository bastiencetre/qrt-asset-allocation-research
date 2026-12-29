import numpy as np
import pandas as pd
import pytest

from qrtlab.config import RET, TURNOVER, VOL


@pytest.fixture
def toy_train() -> pd.DataFrame:
    """150 consecutive days, 12 allocations, anonymised dates in random order."""
    rng = np.random.default_rng(0)
    n_days, n_alloc = 150, 12
    path = rng.normal(0, 0.003, (n_days + 21, n_alloc))
    labels = rng.permutation(n_days)
    rows = []
    for t in range(n_days):
        for a in range(n_alloc):
            history = path[t + 19 - np.arange(20), a] + rng.normal(0, 0.0003, 20)
            rows.append([f"DATE_{labels[t]:04d}", f"ALLOCATION_{a:02d}", *history, path[t + 20, a], t])
    df = pd.DataFrame(rows, columns=["TS", "ALLOCATION", *RET, "target", "true_day"])
    for v in VOL:
        df[v] = rng.normal(size=len(df))
    df[TURNOVER], df["GROUP"] = 0.1, 1
    df = df.sort_values(["TS", "ALLOCATION"], ignore_index=True)
    df["ROW_ID"] = np.arange(len(df))
    return df
