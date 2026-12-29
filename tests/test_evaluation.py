"""Synthetic checks for date-clustered inference."""

import numpy as np
import pytest
from scipy.special import expit

from qrtlab.evaluation import (
    cluster_accuracy,
    cluster_bootstrap,
    holm,
    paired_comparison,
    sign_flip_test,
)


def test_one_row_per_cluster_has_unit_design_effect() -> None:
    correct = np.tile([0, 1], 100)
    clusters = np.array([f"date-{i}" for i in range(len(correct))])
    result = cluster_accuracy(correct, clusters)
    assert result["acc"] == 0.5
    assert result["design_effect"] == pytest.approx(1.0)
    assert result["n_eff"] == pytest.approx(len(correct))


def test_perfectly_correlated_rows_have_cluster_size_design_effect() -> None:
    m = 8
    correct = np.repeat(np.tile([0, 1], 100), m)
    clusters = np.repeat(np.arange(200), m).astype(str)
    result = cluster_accuracy(correct, clusters)
    assert result["design_effect"] == pytest.approx(m, rel=0.01)


def test_unequal_cluster_sizes_use_row_weighted_means() -> None:
    correct = [1, 1, 0, 0, 0, 0]
    clusters = ["first", "first", "second", "second", "second", "second"]
    result = cluster_accuracy(correct, clusters)
    assert result["acc"] == pytest.approx(1 / 3)
    assert result["se_cluster"] == pytest.approx(4 / 9)
    draws = cluster_bootstrap(correct, clusters, n_boot=200, seed=3)
    assert set(draws) == {0.0, 1 / 3, 1.0}


def test_identical_models_have_zero_difference_and_p_one() -> None:
    correct = [1, 0, 1, 1]
    clusters = ["a", "a", "b", "b"]
    result = paired_comparison(correct, correct, clusters)
    assert result == {
        "diff": 0.0,
        "se_cluster": 0.0,
        "t": 0.0,
        "p_value": 1.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
    }
    assert sign_flip_test(correct, correct, clusters, n_perm=99) == 1.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: cluster_accuracy([1, 0], ["a"]),
        lambda: paired_comparison([1, 0], [1], ["a", "b"]),
        lambda: cluster_bootstrap([1, 0], ["a"]),
        lambda: sign_flip_test([1, 0], [0, 1], ["a"]),
        lambda: cluster_accuracy([1, 0], ["a", "a"]),
        lambda: paired_comparison([1, 0], [0, 1], ["a"]),
    ],
)
def test_invalid_lengths_or_too_few_clusters_raise(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_paired_comparison_has_near_nominal_size_under_clustered_null() -> None:
    rng = np.random.default_rng(2026)
    g, m, repetitions = 50, 12, 240
    clusters = np.repeat(np.arange(g), m)
    rejected = 0
    for _ in range(repetitions):
        cluster_effect = rng.normal(0, 0.8, size=g)
        p_a = np.repeat(expit(cluster_effect), m)
        p_b = np.repeat(expit(-cluster_effect), m)
        a = rng.binomial(1, p_a)
        b = rng.binomial(1, p_b)
        rejected += paired_comparison(a, b, clusters)["p_value"] < 0.05
    assert 0.02 <= rejected / repetitions <= 0.09


def test_bootstrap_se_matches_cluster_sandwich() -> None:
    rng = np.random.default_rng(78)
    sizes = rng.integers(5, 25, size=180)
    clusters = np.repeat(np.arange(len(sizes)), sizes).astype(str)
    probabilities = np.repeat(rng.uniform(0.1, 0.9, size=len(sizes)), sizes)
    correct = rng.binomial(1, probabilities)
    se = cluster_accuracy(correct, clusters)["se_cluster"]
    draws = cluster_bootstrap(correct, clusters, n_boot=4000, seed=78)
    assert np.std(draws, ddof=1) == pytest.approx(se, rel=0.08)


def test_sign_flip_uses_cluster_sums_and_plus_one_correction() -> None:
    a = [1, 1, 1, 0, 1]
    b = [0, 0, 0, 1, 0]
    clusters = ["a", "a", "a", "b", "c"]
    p = sign_flip_test(a, b, clusters, n_perm=1000, seed=6)
    assert 0 < p <= 1
    assert p * 1001 == pytest.approx(round(p * 1001))


def test_holm_step_down_adjustment() -> None:
    np.testing.assert_allclose(holm([0.04, 0.001, 0.03, 0.9]), [0.09, 0.004, 0.09, 0.9])
    assert holm([]).size == 0
