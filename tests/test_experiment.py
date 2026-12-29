import pandas as pd

from qrtlab.experiment import nested_history


def test_no_training_row_is_encoded_with_its_own_date(toy_train):
    base = nested_history.encode_train(toy_train)
    date = toy_train["TS"].iloc[0]
    changed = toy_train.copy()
    changed.loc[changed["TS"] == date, "target"] *= -10
    mask = toy_train["TS"] == date
    pd.testing.assert_frame_equal(base[mask], nested_history.encode_train(changed)[mask])


def test_unseen_allocation_is_neutral(toy_train):
    seen = toy_train[toy_train["ALLOCATION"] != "ALLOCATION_00"]
    new = toy_train[toy_train["ALLOCATION"] == "ALLOCATION_00"]
    assert (nested_history(seen, new) == 0).all().all()
