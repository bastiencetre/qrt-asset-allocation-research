import numpy as np
import pandas as pd
import pytest

from qrtlab.config import RET
from qrtlab.economics import break_even, daily_book, inputs_at, net_summary, units_traded


def test_units_bound_holds_for_random_weights():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = (w / np.abs(w).sum() for w in rng.normal(size=(2, 6)))
        p, q = rng.uniform(-1, 1, 2)
        assert np.abs(p * a - q * b).sum() <= units_traded(p, q, np.abs(a - b).sum()) + 1e-12


def test_static_position_only_pays_the_turnover_of_the_allocation():
    assert units_traded(np.array([-1.0]), np.array([-1.0]), np.array([.3]))[0] == pytest.approx(.3)
    assert units_traded(np.array([1.0]), np.array([-1.0]), np.array([0.0]))[0] == pytest.approx(2)


def test_past_inputs_equal_the_inputs_of_the_earlier_row():
    rng = np.random.default_rng(1)
    path = rng.normal(size=(4, 21))  # most recent first: column 0 is one day after column 1
    today = pd.DataFrame(path[:, :20], columns=RET).assign(TS="b")
    before = pd.DataFrame(path[:, 1:], columns=RET).assign(TS="a")
    (x, v), (y, w) = inputs_at(today, 1), inputs_at(before, 0)
    np.testing.assert_allclose(x, y)
    np.testing.assert_allclose(v, w)
    with pytest.raises(ValueError):
        inputs_at(today, 6)


def test_book_costs_and_break_even():
    one = np.ones(4)
    book = daily_book(one, one, np.full(4, .5), np.array([1e-4, 3e-4, 2e-4, 2e-4]), ["a", "a", "b", "b"])
    assert book["gross"].tolist() == pytest.approx([2, 2]) and book["units"].tolist() == [.5, .5]
    assert break_even(book)["bp"] == pytest.approx(4)
    assert net_summary(book, 2)["net_bp"] == pytest.approx(1)
