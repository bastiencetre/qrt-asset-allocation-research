"""Checks on the official files; skipped when they are absent (public clone)."""

import pytest

from qrtlab import data
from qrtlab.config import raw_path

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def frames():
    try:
        raw_path("X_train")
    except FileNotFoundError:
        pytest.skip("official files not available")
    return data.load_train(), data.load_test(), data.load_sample()


def test_raw_files_are_untouched(frames):
    assert all(data.verify_raw().values())


def test_schema_and_sizes(frames):
    train, test, sample = frames
    assert (len(train), len(test), len(sample)) == (527_073, 31_870, 31_870)
    assert data.schema_errors(train, train=True) == []
    assert data.schema_errors(test, train=False) == []


def test_alignment_and_disjoint_dates(frames):
    train, test, sample = frames
    assert (test["ROW_ID"] == sample["ROW_ID"]).all()
    assert not set(train["ROW_ID"]) & set(test["ROW_ID"])
    assert not set(train["TS"]) & set(test["TS"])
    assert set(test["ALLOCATION"]) <= set(train["ALLOCATION"])
