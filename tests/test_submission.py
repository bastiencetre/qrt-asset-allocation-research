import numpy as np
import pandas as pd
import pytest

from qrtlab.submission import build_submission, class_balance, validate_submission


@pytest.fixture
def sample():
    return pd.DataFrame({"ROW_ID": ["a", "b", "c"], "prediction": [0, 0, 0]})


@pytest.fixture
def valid():
    return pd.DataFrame({"ROW_ID": ["a", "b", "c"], "prediction": [0, 1, 0]})


def test_valid_frame_and_build_with_bool_numpy_series(tmp_path, sample):
    target = tmp_path / "submission.csv"
    build_submission(np.array(["a", "b", "c"]), pd.Series([False, True, False]), target, sample)
    assert validate_submission(target, sample) == []
    with pytest.raises(ValueError, match="already exists"):
        build_submission(["a", "b", "c"], [0, 1, 0], target, sample)
    build_submission(["a", "b", "c"], [1, 0, 1], target, sample, overwrite=True)
    assert validate_submission(target, sample) == []


@pytest.mark.parametrize("change, error", [
    (lambda frame: frame.rename(columns={"prediction": "target"}), "columns"),
    (lambda frame: frame.assign(extra=1), "columns"),
    (lambda frame: frame.iloc[:2], "row count"),
    (lambda frame: frame.assign(ROW_ID=["a", "a", "c"]), "unique"),
    (lambda frame: frame.assign(ROW_ID=["a", "x", "c"]), "values differ"),
    (lambda frame: frame.iloc[[1, 0, 2]], "order"),
    (lambda frame: frame.assign(ROW_ID=["a", None, "c"]), "missing values"),
    (lambda frame: frame.assign(prediction=[0, None, 1]), "missing values"),
    (lambda frame: frame.assign(prediction=[0, 0.7, 1]), "integers 0 or 1"),
    (lambda frame: frame.assign(prediction=[0, 2, 1]), "integers 0 or 1"),
    (lambda frame: frame.assign(prediction=[0.0, 1.0, 0.0]), "integers 0 or 1"),
])
def test_each_validation_rule_fails(sample, valid, change, error):
    assert any(error in message for message in validate_submission(change(valid), sample))


def test_invalid_build_never_writes(tmp_path, sample):
    target = tmp_path / "bad.csv"
    with pytest.raises(ValueError, match="integers 0 or 1"):
        build_submission(["a", "b", "c"], [0, 0.7, 1], target, sample)
    assert not target.exists()
    with pytest.raises(ValueError, match="different lengths"):
        build_submission(["a"], [0, 1], target, sample)
    assert not target.exists()


def test_class_balance_warns_on_constant():
    assert class_balance([0, 1, True]) == {0: 1, 1: 2}
    with pytest.warns(UserWarning, match="constant predictions"):
        assert class_balance([False, False]) == {0: 2, 1: 0}
