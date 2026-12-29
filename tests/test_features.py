import numpy as np
import pandas as pd

from qrtlab.config import RET
from qrtlab.features import BENCHMARK_FEATURES, HORIZONS, benchmark_features


def official(df: pd.DataFrame) -> pd.DataFrame:
    """Transcription of the loop of the official notebook, used as an oracle."""
    df = df.copy()
    for i in HORIZONS:
        df[f"AVERAGE_PERF_{i}"] = df[RET[:i]].mean(axis=1)
        df[f"ALLOCATIONS_AVERAGE_PERF_{i}"] = df.groupby("TS")[f"AVERAGE_PERF_{i}"].transform("mean")
    df["STD_PERF_20"] = df[RET].std(axis=1)
    df["ALLOCATIONS_STD_PERF_20"] = df.groupby("TS")["STD_PERF_20"].transform("mean")
    return df[BENCHMARK_FEATURES]


def test_matches_the_official_construction(toy_train):
    toy_train.loc[3, "RET_20"] = np.nan
    pd.testing.assert_frame_equal(benchmark_features(toy_train), official(toy_train))
    assert len(BENCHMARK_FEATURES) == 53


def test_ignores_the_target(toy_train):
    changed = toy_train.assign(target=-toy_train["target"])
    pd.testing.assert_frame_equal(benchmark_features(toy_train), benchmark_features(changed))


def test_each_date_is_computed_independently(toy_train):
    one = toy_train[toy_train["TS"] == toy_train["TS"].iloc[0]]
    pd.testing.assert_frame_equal(benchmark_features(toy_train).loc[one.index], benchmark_features(one))
