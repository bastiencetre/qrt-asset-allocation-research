"""Inference for row-weighted accuracy with date-level dependence."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _group(values: object, clusters: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return values, cluster sums, and cluster counts after validation."""
    x = np.asarray(values, dtype=float)
    labels = np.asarray(clusters)
    if x.ndim != 1 or labels.ndim != 1 or len(x) != len(labels):
        raise ValueError("values and clusters must be one-dimensional and have equal lengths")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite")
    codes, unique = pd.factorize(labels, sort=False)
    if len(unique) < 2 or np.any(codes < 0):
        raise ValueError("at least two non-missing clusters are required")
    counts = np.bincount(codes, minlength=len(unique))
    sums = np.bincount(codes, weights=x, minlength=len(unique))
    return x, sums, counts


def _paired_values(correct_a: object, correct_b: object) -> np.ndarray:
    """Validate paired row arrays and return their differences."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError("paired arrays must be one-dimensional and have equal lengths")
    return a - b


def _cluster_se(sums: np.ndarray, counts: np.ndarray, mean: float) -> float:
    """Compute sqrt(G/(G-1) * sum_g (S_g - n_g*mean)^2) / N."""
    g = len(counts)
    residual = sums - counts * mean
    return float(np.sqrt(g / (g - 1) * np.dot(residual, residual)) / counts.sum())


def cluster_accuracy(correct: object, clusters: object) -> dict[str, float | int]:
    """Estimate accuracy and its date-clustered uncertainty.

    For cluster sums S_g, sizes n_g, G clusters, and N rows, the sandwich
    standard error is sqrt[G/(G-1) * sum_g(S_g - n_g*acc)^2] / N.
    The IID standard error is the sample standard deviation divided by sqrt(N).
    Design effect is (se_cluster/se_iid)^2 and n_eff is N/design_effect.
    """
    x, sums, counts = _group(correct, clusters)
    n = len(x)
    acc = float(sums.sum() / n)
    se_iid = float(np.sqrt(np.sum((x - acc) ** 2) / (n * (n - 1))))
    se_cluster = _cluster_se(sums, counts, acc)
    if se_iid == 0:
        design_effect = 1.0 if se_cluster == 0 else float("inf")
    else:
        design_effect = (se_cluster / se_iid) ** 2
    n_eff = n / design_effect if design_effect > 0 else float("inf")
    return {
        "acc": acc,
        "se_iid": se_iid,
        "se_cluster": se_cluster,
        "design_effect": design_effect,
        "n": n,
        "n_clusters": len(counts),
        "n_eff": n_eff,
    }


def paired_comparison(
    correct_a: object, correct_b: object, clusters: object
) -> dict[str, float]:
    """Compare paired accuracies using a cluster sandwich and Student t.

    With d_i = correct_a_i - correct_b_i, diff = sum_i d_i / N and
    se_cluster = sqrt[G/(G-1) * sum_g(S_g - n_g*diff)^2] / N.
    The two-sided p-value and 95% interval use G-1 degrees of freedom.
    """
    d, sums, counts = _group(_paired_values(correct_a, correct_b), clusters)
    diff = float(sums.sum() / len(d))
    se = _cluster_se(sums, counts, diff)
    if se == 0:
        t = 0.0 if diff == 0 else float(np.copysign(np.inf, diff))
        p_value = 1.0 if diff == 0 else 0.0
    else:
        t = diff / se
        p_value = float(2 * stats.t.sf(abs(t), df=len(counts) - 1))
    margin = float(stats.t.ppf(0.975, df=len(counts) - 1) * se)
    return {
        "diff": diff,
        "se_cluster": se,
        "t": t,
        "p_value": p_value,
        "ci_low": diff - margin,
        "ci_high": diff + margin,
    }


def cluster_bootstrap(
    values: object, clusters: object, n_boot: int = 2000, seed: int = 42
) -> np.ndarray:
    """Resample G whole clusters and return sum_g S_g / sum_g n_g per draw."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    _, sums, counts = _group(values, clusters)
    g = len(counts)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=float)
    batch = max(1, 1_000_000 // g)
    for start in range(0, n_boot, batch):
        stop = min(start + batch, n_boot)
        draws = rng.integers(g, size=(stop - start, g))
        out[start:stop] = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return out


def sign_flip_test(
    correct_a: object,
    correct_b: object,
    clusters: object,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """Return (1 + extreme flips)/(1 + n_perm) for whole-cluster sign flips.

    The statistic is |sum_g S_g|, where S_g sums paired row differences.
    """
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    _, sums, _ = _group(_paired_values(correct_a, correct_b), clusters)
    observed = abs(sums.sum())
    rng = np.random.default_rng(seed)
    batch = max(1, 1_000_000 // len(sums))
    extreme = 0
    for start in range(0, n_perm, batch):
        size = min(batch, n_perm - start)
        signs = 2 * rng.integers(2, size=(size, len(sums)), dtype=np.int8) - 1
        extreme += int(np.count_nonzero(np.abs(signs @ sums) >= observed))
    return (extreme + 1) / (n_perm + 1)


def holm(p_values: object) -> np.ndarray:
    """Adjust p-values by Holm's step-down rule: max_{j<=i}(m-j)*p_(j)."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must be a one-dimensional array in [0, 1]")
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return adjusted
