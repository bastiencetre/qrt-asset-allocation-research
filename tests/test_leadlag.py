import numpy as np

from qrtlab.experiment import allocation_history
from qrtlab.leadlag import factor_leadlag, own_memory


def test_predictions_do_not_use_the_target_of_the_scored_rows(toy_train):
    day = toy_train["true_day"]
    tr, va = toy_train[day < 100], toy_train[day > 125]
    flipped = va.assign(target=-va["target"])
    for f in (factor_leadlag, own_memory):
        a, b = f(tr, va), f(tr, flipped)
        assert np.isfinite(a).all() and len(a) == len(va)
        np.testing.assert_array_equal(a, b)
    assert allocation_history(tr, va).equals(allocation_history(tr, flipped))
