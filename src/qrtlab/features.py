"""Feature construction. Everything here uses past returns/volumes only, never the target."""

from __future__ import annotations

import pandas as pd

from .config import RET, TURNOVER, VOL

HORIZONS = (3, 5, 10, 15, 20)

BENCHMARK_FEATURES = (
    RET
    + VOL
    + [TURNOVER]
    + [f"AVERAGE_PERF_{h}" for h in HORIZONS]
    + [f"ALLOCATIONS_AVERAGE_PERF_{h}" for h in HORIZONS]
    + ["STD_PERF_20", "ALLOCATIONS_STD_PERF_20"]
)


def benchmark_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 53 features of the official notebook, in the same order.

    `ALLOCATIONS_*` columns are means over the allocations present on the same date. They only use
    returns known at prediction time, so they are contemporaneous but not target-leaking.
    """
    new = {}
    for h in HORIZONS:
        new[f"AVERAGE_PERF_{h}"] = df[RET[:h]].mean(axis=1)
        new[f"ALLOCATIONS_AVERAGE_PERF_{h}"] = (
            new[f"AVERAGE_PERF_{h}"].groupby(df["TS"]).transform("mean")
        )
    new["STD_PERF_20"] = df[RET].std(axis=1)
    new["ALLOCATIONS_STD_PERF_20"] = new["STD_PERF_20"].groupby(df["TS"]).transform("mean")
    return pd.concat([df[RET + VOL + [TURNOVER]], pd.DataFrame(new)], axis=1)[BENCHMARK_FEATURES]
