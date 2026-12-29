"""Oracle tests for qrtlab.evaluation against naive loops and closed forms."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from qrtlab.evaluation import (
    cluster_accuracy,
    cluster_bootstrap,
    holm,
    paired_comparison,
    sign_flip_test,
)


def _naive_cluster_stats(values: list[float], clusters: list[str]) -> tuple[float, float, float, int]:
    """Brute-force loop computing (mean, se_iid, se_cluster, n_clusters)."""
    n = len(values)
    mean = sum(values) / n
    se_iid = math.sqrt(sum((v - mean) ** 2 for v in values) / (n * (n - 1)))
    by_cluster: dict[str, list[float]] = {}
    for v, c in zip(values, clusters):
        by_cluster.setdefault(c, []).append(v)
    g = len(by_cluster)
    ss = 0.0
    for vals in by_cluster.values():
        s_g = sum(vals)
        n_g = len(vals)
        ss += (s_g - n_g * mean) ** 2
    se_cluster = math.sqrt((g / (g - 1)) * ss) / n
    return mean, se_iid, se_cluster, g


def _naive_holm(p_values: list[float]) -> list[float]:
    """Brute-force step-down Holm adjustment."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    out = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        running_max = max(running_max, (m - rank) * p)
        out[orig_idx] = min(1.0, running_max)
    return out


def test_cluster_accuracy_matches_naive_loop() -> None:
    rng = np.random.default_rng(101)
    sizes = rng.integers(1, 13, size=25)
    clusters = np.repeat([f"D_{i:02d}" for i in range(len(sizes))], sizes)
    probs = np.repeat(rng.uniform(0.15, 0.85, size=len(sizes)), sizes)
    correct = rng.binomial(1, probs).astype(float)
    perm = rng.permutation(len(correct))
    correct, clusters = correct[perm], clusters[perm]

    got = cluster_accuracy(correct, clusters)
    mean, se_iid, se_cluster, g = _naive_cluster_stats(correct.tolist(), clusters.tolist())
    deff = (se_cluster / se_iid) ** 2
    assert got["acc"] == pytest.approx(mean)
    assert got["se_iid"] == pytest.approx(se_iid)
    assert got["se_cluster"] == pytest.approx(se_cluster)
    assert got["design_effect"] == pytest.approx(deff)
    assert got["n"] == len(correct)
    assert got["n_clusters"] == g
    assert got["n_eff"] == pytest.approx(len(correct) / deff)


def test_cluster_accuracy_closed_form_equal_clusters() -> None:
    rng = np.random.default_rng(102)
    g, m = 30, 7
    cluster_means = rng.uniform(0.1, 0.9, size=g)
    correct = rng.binomial(1, np.repeat(cluster_means, m)).astype(float)
    clusters = np.repeat(np.arange(g), m).astype(str)

    got = cluster_accuracy(correct, clusters)
    per_cluster = correct.reshape(g, m).mean(axis=1)
    expected_se = float(np.std(per_cluster, ddof=1) / math.sqrt(g))
    assert got["acc"] == pytest.approx(float(per_cluster.mean()))
    assert got["se_cluster"] == pytest.approx(expected_se)


def test_cluster_accuracy_constant_values_zero_variance() -> None:
    got = cluster_accuracy([1, 1, 1, 1, 1, 1], ["a", "a", "b", "b", "c", "c"])
    assert got["acc"] == 1.0
    assert got["se_iid"] == 0.0
    assert got["se_cluster"] == 0.0
    assert got["design_effect"] == 1.0
    assert got["n_eff"] == 6.0


def test_cluster_accuracy_zero_between_cluster_variance() -> None:
    # Every cluster has mean 0.5 so se_cluster == 0 while se_iid > 0.
    got = cluster_accuracy([1, 0, 1, 0, 1, 0], ["a", "a", "b", "b", "c", "c"])
    assert got["acc"] == pytest.approx(0.5)
    assert got["se_cluster"] == 0.0
    assert got["design_effect"] == 0.0
    assert math.isinf(got["n_eff"])


def test_paired_comparison_matches_naive_loop() -> None:
    rng = np.random.default_rng(103)
    sizes = rng.integers(2, 10, size=20)
    clusters = np.repeat([f"C_{i}" for i in range(len(sizes))], sizes)
    a = rng.binomial(1, 0.55, size=len(clusters)).astype(float)
    b = rng.binomial(1, 0.50, size=len(clusters)).astype(float)
    perm = rng.permutation(len(clusters))
    a, b, clusters = a[perm], b[perm], clusters[perm]

    got = paired_comparison(a, b, clusters)
    diff, _, se, g = _naive_cluster_stats((a - b).tolist(), clusters.tolist())
    t_stat = diff / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=g - 1))
    margin = float(stats.t.ppf(0.975, df=g - 1) * se)

    assert got["diff"] == pytest.approx(diff)
    assert got["se_cluster"] == pytest.approx(se)
    assert got["t"] == pytest.approx(t_stat)
    assert got["p_value"] == pytest.approx(p_val)
    assert got["ci_low"] == pytest.approx(diff - margin)
    assert got["ci_high"] == pytest.approx(diff + margin)


def test_paired_comparison_zero_variance_nonzero_diff() -> None:
    a = [1, 0, 1, 1, 0, 0]
    b = [0, 0, 0, 0, 0, 0]
    clusters = ["x", "x", "y", "y", "y", "y"]
    got = paired_comparison(a, b, clusters)
    assert got["diff"] == pytest.approx(0.5)
    assert got["se_cluster"] == 0.0
    assert got["t"] == float("inf")
    assert got["p_value"] == 0.0
    assert got["ci_low"] == pytest.approx(0.5)
    assert got["ci_high"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "p_values",
    [
        [],
        [0.03],
        [0.0, 0.01, 0.01, 0.04, 0.5, 1.0],
        [0.8, 0.02, 0.005, 0.02, 0.03, 0.15],
    ],
)
def test_holm_matches_naive_loop(p_values: list[float]) -> None:
    got = holm(p_values)
    expected = _naive_holm(p_values)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_sign_flip_matches_exact_enumeration() -> None:
    # 5 clusters with unequal sums: S = [3, -1, 2, 1, -1], observed |sum| = 4.
    cluster_sums = [3, -1, 2, 1, -1]
    a, b, clusters = [], [], []
    for idx, s in enumerate(cluster_sums):
        label = f"g{idx}"
        if s >= 0:
            a.extend([1] * s + [1, 0])
            b.extend([0] * s + [1, 0])
        else:
            a.extend([0] * (-s) + [1, 0])
            b.extend([1] * (-s) + [1, 0])
        clusters.extend([label] * (abs(s) + 2))

    obs = abs(sum(cluster_sums))
    all_flips = list(itertools.product((-1, 1), repeat=len(cluster_sums)))
    exact_p = sum(
        abs(sum(sign * val for sign, val in zip(signs, cluster_sums))) >= obs
        for signs in all_flips
    ) / len(all_flips)

    mc_p = sign_flip_test(a, b, clusters, n_perm=30000, seed=7)
    assert mc_p == pytest.approx(exact_p, abs=0.015)


def test_cluster_bootstrap_matches_exact_enumeration() -> None:
    # 3 clusters with unequal sizes so all 3^3 = 27 ordered draws are enumerable.
    values = [1, 1, 0, 1, 0, 0, 0]
    clusters = ["c0", "c0", "c1", "c1", "c2", "c2", "c2"]
    sums = [2.0, 1.0, 0.0]
    counts = [2, 2, 3]

    exact_vals = [
        sum(sums[i] for i in draw) / sum(counts[i] for i in draw)
        for draw in itertools.product(range(3), repeat=3)
    ]
    exact_mean = float(np.mean(exact_vals))
    exact_std = float(np.std(exact_vals, ddof=0))
    exact_support = set(round(v, 12) for v in exact_vals)

    draws = cluster_bootstrap(values, clusters, n_boot=30000, seed=11)
    assert set(round(float(v), 12) for v in np.unique(draws)) == exact_support
    assert float(np.mean(draws)) == pytest.approx(exact_mean, abs=0.005)
    assert float(np.std(draws, ddof=1)) == pytest.approx(exact_std, abs=0.005)


def test_clustered_ci_95_coverage_monte_carlo() -> None:
    # Known clustered DGP: latent cluster shock u_g ~ N(0, 1), row noise eps ~ N(0, 1).
    # P(A_i = 1) = Phi(mu / sqrt(2)), P(B_i = 1) = 0.5, so true diff = Phi(mu / sqrt(2)) - 0.5.
    rng = np.random.default_rng(202604)
    g, reps = 50, 400
    mu = 0.25
    true_diff = float(stats.norm.cdf(mu / math.sqrt(2.0)) - 0.5)
    sizes = rng.integers(6, 15, size=g)
    clusters = np.repeat(np.arange(g), sizes)
    n = len(clusters)

    covered_cluster = 0
    covered_iid = 0
    for _ in range(reps):
        u_a = rng.normal(0.0, 1.0, size=g)
        u_b = rng.normal(0.0, 1.0, size=g)
        a = (np.repeat(u_a, sizes) + rng.normal(0.0, 1.0, size=n) + mu > 0).astype(float)
        b = (np.repeat(u_b, sizes) + rng.normal(0.0, 1.0, size=n) > 0).astype(float)
        res = paired_comparison(a, b, clusters)
        covered_cluster += res["ci_low"] <= true_diff <= res["ci_high"]

        d = a - b
        iid_se = float(np.std(d, ddof=1) / math.sqrt(n))
        covered_iid += abs(float(d.mean()) - true_diff) <= 1.96 * iid_se

    coverage = covered_cluster / reps
    iid_coverage = covered_iid / reps
    assert 0.91 <= coverage <= 0.98
    assert iid_coverage < 0.70
