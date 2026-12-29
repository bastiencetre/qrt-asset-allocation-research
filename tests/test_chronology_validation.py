import numpy as np
import pytest

from qrtlab.chronology import infer_segments
from qrtlab.validation import block_kfold, date_kfold, row_kfold, walk_forward


def test_recovers_the_shuffled_order(toy_train):
    seg = infer_segments(toy_train)
    true = toy_train.drop_duplicates("TS").set_index("TS")["true_day"]
    assert seg["segment"].nunique() == 1
    assert (true[seg["TS"]].to_numpy() == seg["position"].to_numpy()).all()


def test_refuses_the_test_set(toy_train):
    with pytest.raises(ValueError):
        infer_segments(toy_train.drop(columns="target"))


def test_date_kfold_never_splits_a_date(toy_train):
    ts = toy_train["TS"]
    seen = np.zeros(len(ts), int)
    for tr, va in date_kfold(ts):
        assert not set(ts[tr]) & set(ts[va])
        seen += va
    assert (seen == 1).all()


def test_row_kfold_does_split_dates(toy_train):
    tr, va = next(row_kfold(toy_train["TS"]))
    assert set(toy_train["TS"][tr]) & set(toy_train["TS"][va])


@pytest.mark.parametrize("block", [None, 30])
def test_block_kfold_purges_both_sides(toy_train, block):
    ts, day = toy_train["TS"], toy_train["true_day"].to_numpy()
    seen = np.zeros(len(ts), int)
    for tr, va in block_kfold(ts, infer_segments(toy_train), n_splits=3, block=block, purge=20):
        gap = np.abs(np.unique(day[tr])[:, None] - np.unique(day[va])[None])
        assert gap.min() > 20
        seen += va
    assert (seen == 1).all()


def test_walk_forward_trains_on_the_past_only(toy_train):
    day = toy_train["true_day"].to_numpy()
    splits = list(walk_forward(toy_train["TS"], infer_segments(toy_train), n_splits=3))
    assert len(splits) == 3
    for tr, va in splits:
        assert day[tr].max() + 20 < day[va].min()


def test_overlap_purge_crosses_a_gap(toy_train):
    """Removing one day breaks the chain; the purge must still see the neighbours."""
    from qrtlab.chronology import overlap_matrix

    broken = toy_train[toy_train["true_day"] != 75].reset_index(drop=True)
    seg, over = infer_segments(broken), overlap_matrix(broken)
    assert seg["segment"].nunique() == 2
    day = broken["true_day"].to_numpy()
    for tr, va in block_kfold(broken["TS"], seg, n_splits=2, overlap=over):
        assert np.abs(np.unique(day[tr])[:, None] - np.unique(day[va])[None]).min() > 15


def test_walk_forward_rejects_a_training_set_smaller_than_the_purge(toy_train):
    with pytest.raises(ValueError):
        list(walk_forward(toy_train["TS"], infer_segments(toy_train), min_train=0.1))
