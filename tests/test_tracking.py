import json
from datetime import datetime

import pandas as pd
import pytest

from qrtlab import config
from qrtlab.tracking import load_experiments, log_experiment, write_table


def record(**changes):
    entry = {
        "hypothesis": "more signal", "features": ["x"], "protocol": "two folds",
        "model": "baseline", "params": {}, "seed": 42,
        "fold_scores": [0.2, 0.4], "conclusion": "improved",
        "limitations": "small sample", "decision": "keep",
    }
    entry.update(changes)
    return entry


def test_empty_registry_and_append(tmp_path):
    assert load_experiments(tmp_path).empty
    assert log_experiment(record(), tmp_path) == "EXP-0001"
    assert log_experiment(record(decision="reject", data_sha256={"x": "hash"}), tmp_path) == "EXP-0002"
    lines = (tmp_path / "results" / "experiments.jsonl").read_text().splitlines()
    assert len(lines) == 2
    first, second = map(json.loads, lines)
    assert first["data_sha256"] == config.RAW_SHA256
    assert second["data_sha256"] == {"x": "hash"}
    assert first["git_commit"] is None and first["git_dirty"] is None
    assert first["mean_score"] == pytest.approx(0.3)
    assert first["std_score"] == pytest.approx(2**0.5 * 0.1)
    assert first["min_score"] == 0.2 and first["max_score"] == 0.4
    assert datetime.fromisoformat(first["date"]).utcoffset().total_seconds() == 0
    assert load_experiments(tmp_path)["id"].tolist() == ["EXP-0001", "EXP-0002"]


def test_next_id_uses_max_and_table_is_sorted(tmp_path):
    path = tmp_path / "results" / "experiments.jsonl"
    path.parent.mkdir()
    path.write_text('{"id":"EXP-0003","hypothesis":"third"}\n{"id":"EXP-0001","hypothesis":"first"}\n')
    assert log_experiment(record(), tmp_path) == "EXP-0004"
    table = write_table(tmp_path).read_text()
    assert table.index("EXP-0001") < table.index("EXP-0003") < table.index("EXP-0004")


@pytest.mark.parametrize("bad", [
    {"decision": "maybe"},
    {"fold_scores": [0.2, float("nan")]},
    {"fold_scores": [float("inf")]},
    {"fold_scores": []},
    {"params": {"bad": object()}},
])
def test_invalid_record_writes_nothing(tmp_path, bad):
    with pytest.raises(ValueError):
        log_experiment(record(**bad), tmp_path)
    assert not (tmp_path / "results" / "experiments.jsonl").exists()


def test_missing_each_required_key_writes_nothing(tmp_path):
    for key in record():
        entry = record()
        del entry[key]
        with pytest.raises(ValueError, match="missing required keys"):
            log_experiment(entry, tmp_path)
    assert not (tmp_path / "results" / "experiments.jsonl").exists()


def test_single_fold_has_no_sample_std(tmp_path):
    log_experiment(record(fold_scores=[0.5]), tmp_path)
    assert pd.isna(load_experiments(tmp_path).loc[0, "std_score"])
