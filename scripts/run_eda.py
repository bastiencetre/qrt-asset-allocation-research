"""Exploratory analysis: figures in reports/figures and every quoted number in reports/eda_summary.json."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from qrtlab import plotting as P
from qrtlab.chronology import infer_segments, return_cube, shift_similarity
from qrtlab.config import RET, ROOT, TURNOVER, VOL
from qrtlab.data import load_test, load_train, schema_errors, verify_raw
from qrtlab.evaluation import cluster_accuracy, paired_comparison

out: dict = {}
P.use_style()
train, test = load_train(), load_test()
y, up = train["target"], (train["target"] > 0).to_numpy()


def describe(df: pd.DataFrame) -> dict:
    size = df.groupby("TS").size()
    return {
        "rows": len(df), "dates": df["TS"].nunique(), "allocations": df["ALLOCATION"].nunique(),
        "allocations_per_date": {k: float(v) for k, v in size.describe().items()},
        "rows_per_group": df["GROUP"].value_counts().sort_index().to_dict(),
        "missing_share": {c: float(v) for c, v in df.isna().mean().items() if v > 0},
        "infinite": int(np.isinf(df[RET + VOL + [TURNOVER]]).sum().sum()),
        "share_dates_full_volume_1": float((df["SIGNED_VOLUME_1"].isna().groupby(df["TS"]).mean() == 0).mean()),
    }


def structure() -> None:
    out["integrity"] = {"sha256": verify_raw(), "train": schema_errors(train, train=True),
                        "test": schema_errors(test, train=False)}
    out["train"], out["test"] = describe(train), describe(test)
    out["common_dates"] = len(set(train["TS"]) & set(test["TS"]))
    out["common_allocations"] = len(set(train["ALLOCATION"]) & set(test["ALLOCATION"]))
    size = train.groupby("TS").size()
    out["rare_allocations"] = train["ALLOCATION"].value_counts().tail(3).to_dict()
    out["distinct_universe_sizes"] = size.value_counts().head(6).to_dict()


def target() -> None:
    z = y / train[RET].std(axis=1)
    date_mean = y.groupby(train["TS"]).transform("mean")
    out["target"] = {
        "mean": y.mean(), "std": y.std(), "skew": y.skew(), "excess_kurtosis": y.kurt(),
        "excess_kurtosis_vol_scaled": z.kurt(), "positive_share": float(up.mean()),
        "zeros": int((y == 0).sum()), "variance_explained_by_date": date_mean.var() / y.var(),
        "positive_share_by_group": (y > 0).groupby(train["GROUP"]).mean().to_dict(),
        "abs_autocorrelation": {k: train["RET_1"].abs().corr(train[f"RET_{k+1}"].abs()) for k in (1, 5, 10, 19)},
    }
    by_date = (y > 0).groupby(train["TS"]).mean()
    out["target"]["positive_share_by_date_quantiles"] = by_date.quantile([0, .05, .5, .95, 1]).to_dict()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    s = (y - y.mean()) / y.std()
    bins = np.linspace(-8, 8, 121)
    a.hist(s, bins, density=True, color=P.BLUE, alpha=.85, label="target (standardised)")
    grid = np.linspace(-8, 8, 400)
    a.plot(grid, stats.norm.pdf(grid), color=P.ORANGE, label="normal")
    a.set(yscale="log", ylim=(1e-5, 20), xlabel="standard deviations", ylabel="density (log)",
          title=f"Heavy tails: excess kurtosis {y.kurt():.1f}")
    a.legend()
    b.hist(by_date, np.linspace(0, 1, 41), color=P.BLUE, edgecolor="white", linewidth=.6)
    b.axvline(.5, color=P.MUTED, lw=1, ls="--")
    b.set(xlabel="share of allocations with target > 0 on a date", ylabel="dates",
          title="Signs move together within a date")
    P.save(fig, "01_target")


def date_corr(a: pd.Series) -> tuple[float, float]:
    """Pooled correlation with the target; standard error from 200 date-level bootstrap draws."""
    ok = a.notna()
    x = a[ok] - a[ok].mean()
    t = y[ok] - y[ok].mean()
    parts = pd.DataFrame({"xy": x * t, "xx": x * x, "tt": t * t}).groupby(train["TS"][ok]).sum().to_numpy()
    rng = np.random.default_rng(0)
    draws = parts[rng.integers(len(parts), size=(200, len(parts)))].sum(axis=1)
    s = parts.sum(axis=0)
    return s[0] / np.sqrt(s[1] * s[2]), float(np.std(draws[:, 0] / np.sqrt(draws[:, 1] * draws[:, 2])))


def lag_signal() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, cols, label in zip(axes, (RET, VOL), ("returns RET_k", "signed volumes SIGNED_VOLUME_k")):
        est = np.array([date_corr(train[c]) for c in cols])
        out[f"corr_target_{cols[0][:-2].lower()}"] = {c: {"corr": e, "se": s} for c, (e, s) in zip(cols, est)}
        ax.axhline(0, color=P.MUTED, lw=.8)
        ax.errorbar(range(1, 21), est[:, 0], 1.96 * est[:, 1], fmt="o", ms=5, color=P.BLUE, lw=1.4)
        ax.set(xlabel="lag k (1 = most recent day)", title=f"Past {label}", xticks=range(1, 21, 2))
    axes[0].set_ylabel("correlation with target (95% CI)")
    P.save(fig, "02_signal_by_lag")


def overlap() -> pd.DataFrame:
    allocations = sorted(train["ALLOCATION"].unique())
    a, _ = return_cube(train, allocations)
    b, _ = return_cube(test, allocations)

    def best(x, z, shift, same):
        s = shift_similarity(x, z, shift)
        if same:
            np.fill_diagonal(s, -1)
        return s.max(axis=1)

    # Reversing the lags of one side keeps volatility and correlations but destroys any alignment.
    series = {"train → train": best(a, a, 1, True), "null (lags reversed)": best(a[:, ::-1], a, 1, True),
              "test → train": best(b, a, 1, False)}
    out["overlap_best_similarity_shift1"] = {
        k: {"median": float(np.median(v)), "share_above_0.9": float((v > .9).mean())} for k, v in series.items()}
    # Aggregate exposure only: nothing is matched, stored or used for the test set.
    out["test_test_share_above_0.5_by_shift"] = {
        s: float((best(b, b, s, True) > .5).mean()) for s in (1, 2, 5, 10)}
    out["test_train_share_above_0.5_by_shift"] = {
        s: float((best(b, a, s, False) > .5).mean()) for s in (1, 2, 5, 10)}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for (k, v), c in zip(series.items(), (P.BLUE, P.ORANGE, P.AQUA)):
        ax.hist(v, np.linspace(0, 1, 61), density=True, color=c, alpha=.75, label=k)
    ax.set(xlabel="similarity with the best candidate for the next trading day", ylabel="density",
           title="Training windows overlap, test windows do not")
    ax.legend()
    P.save(fig, "03_window_overlap")
    seg = infer_segments(train)
    out["segments"] = seg.groupby("segment").size().to_dict()
    m = train[["TS", "ALLOCATION", "RET_1", "target"]].merge(seg, on="TS")
    nxt = m.assign(position=m["position"] - 1)[["segment", "position", "ALLOCATION", "RET_1"]]
    j = m.merge(nxt, on=["segment", "position", "ALLOCATION"], suffixes=("", "_next"))
    out["target_vs_next_RET_1"] = {"corr": j["target"].corr(j["RET_1_next"]), "pairs": len(j),
                                   "sign_agreement": float(((j["target"] > 0) == (j["RET_1_next"] > 0)).mean())}
    return seg


def regimes(seg: pd.DataFrame) -> None:
    d = train.merge(seg, on="TS")
    d["correct"] = (d["RET_1"] > 0) == (d["target"] > 0)
    long = d["segment"].isin([0, 1, 2])
    offset = d["segment"].map({0: 0, 1: 1609, 2: 1609 + 518})
    d["t"] = d["position"] + offset
    d = d[long]
    rows = []
    for k, g in d.groupby(d["t"] // 126):
        r = cluster_accuracy(g["correct"], g["TS"])
        rows.append((g["t"].median(), r["acc"], r["se_cluster"], len(g) / g["TS"].nunique()))
    r = np.array(rows)
    out["momentum_1d_by_half_year"] = [{"day": a, "acc": b, "se": c, "allocations": n} for a, b, c, n in rows]
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, height_ratios=[2, 1])
    a.axhline(50, color=P.MUTED, lw=1, ls="--")
    a.errorbar(r[:, 0], r[:, 1] * 100, 196 * r[:, 2], fmt="o", ms=6, color=P.BLUE, lw=1.6)
    a.set(ylabel="accuracy, % (95% CI)", title="1-day momentum rule by half-year: the edge is not stationary")
    b.plot(d.groupby("t").size().rolling(5, center=True).median(), color=P.BLUE)
    b.set(ylabel="allocations", xlabel="trading day (order inferred from window overlap; gaps between segments unknown)",
          title="Universe size")
    for x in (1609, 1609 + 518):
        a.axvline(x, color=P.GRID, lw=1.5)
        b.axvline(x, color=P.GRID, lw=1.5)
    P.save(fig, "04_regimes")
    early = set(d[d["t"] < 100]["ALLOCATION"])
    late = d[d["segment"] > 0]
    old = late["ALLOCATION"].isin(early)
    out["late_period_momentum"] = {n: cluster_accuracy(g["correct"], g["TS"])
                                   for n, g in (("oldest_65", late[old]), ("newer", late[~old]))}
    by_date = d.groupby("t")["correct"].mean()
    out["accuracy_by_date_autocorrelation"] = {k: by_date.autocorr(k) for k in (1, 2, 5, 20)}
    full = d["SIGNED_VOLUME_1"].isna().groupby(d["TS"]).transform("mean") == 0
    gaps = np.diff(np.sort(d.loc[full & (d["segment"] == 0), "position"].unique()))
    pos = d[["TS"]].assign(up=d["target"] > 0)
    dates = pos.groupby("TS")["up"].mean()
    isfull = full.groupby(d["TS"]).first()
    test_ = stats.ttest_ind(dates[isfull], dates[~isfull])
    out["full_volume_days"] = {"share": float(isfull.mean()), "median_gap_days": float(np.median(gaps)),
                               "share_gaps_4_to_5": float(np.isin(gaps, (4, 5)).mean()),
                               "positive_share_full": dates[isfull].mean(),
                               "positive_share_other": dates[~isfull].mean(), "p_value": float(test_.pvalue)}


def correlations() -> None:
    wide = train.pivot(index="TS", columns="ALLOCATION", values="target")
    c = wide.corr(min_periods=300)
    group = train.drop_duplicates("ALLOCATION").set_index("ALLOCATION")["GROUP"].loc[c.index]
    v = c.to_numpy()
    same = np.equal.outer(group.to_numpy(), group.to_numpy())
    iu = np.triu_indices_from(v, 1)
    ok = ~np.isnan(v[iu])
    cc = np.nan_to_num(v)
    eig = np.linalg.eigvalsh(cc)[::-1] / np.trace(cc)
    out["cross_correlation"] = {
        "quantiles": dict(zip(("5%", "50%", "95%", "max"), np.quantile(v[iu][ok], [.05, .5, .95, 1]))),
        "mean_within_group": float(v[iu][ok & same[iu]].mean()),
        "mean_between_groups": float(v[iu][ok & ~same[iu]].mean()),
        "mean_abs_within_group": float(np.abs(v[iu][ok & same[iu]]).mean()),
        "mean_abs_between_groups": float(np.abs(v[iu][ok & ~same[iu]]).mean()),
        "first_eigenvalues_share": eig[:5].tolist(), "participation_ratio": 1 / np.sum(eig**2)}
    order = []
    from scipy.cluster.hierarchy import leaves_list, linkage
    for g in sorted(group.unique()):
        idx = np.flatnonzero(group.to_numpy() == g)
        order += list(idx[leaves_list(linkage(cc[np.ix_(idx, idx)], "average"))])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cc[np.ix_(order, order)], cmap=P.DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
    edges = np.cumsum(group.value_counts().sort_index())
    for e in edges[:-1]:
        ax.axhline(e - .5, color=P.INK, lw=.8)
        ax.axvline(e - .5, color=P.INK, lw=.8)
    mid = edges - group.value_counts().sort_index() / 2
    ax.set_xticks(mid, [f"group {g}" for g in edges.index])
    ax.set_yticks(mid, [f"group {g}" for g in edges.index])
    ax.grid(False)
    ax.set_title("Correlation of daily targets between allocations")
    fig.colorbar(im, shrink=.8)
    P.save(fig, "05_cross_correlation")


def drift_and_slices() -> None:
    rows = {}
    for c in RET[:1] + [RET[-1], VOL[1], VOL[-1], TURNOVER]:
        k = stats.ks_2samp(train[c].dropna(), test[c].dropna())
        rows[c] = {"ks": float(k.statistic), "std_train": train[c].std(), "std_test": test[c].std()}
    out["train_test_ks"] = rows
    correct = (train["RET_1"] > 0) == up
    out["momentum_by_group"] = {g: cluster_accuracy(correct[i], train["TS"][i])
                                for g, i in train.groupby("GROUP").groups.items()}
    q = pd.qcut(train[TURNOVER], 5, labels=False)
    out["momentum_by_turnover_quintile"] = {int(k): cluster_accuracy(correct[q == k], train["TS"][q == k])
                                            for k in range(5)}
    strength = pd.qcut((train["RET_1"].abs() / train[RET].std(axis=1)), 10, labels=False)
    res = [cluster_accuracy(correct[strength == k], train["TS"][strength == k]) for k in range(10)]
    out["momentum_by_relative_move_decile"] = res
    out["majority_vs_momentum"] = paired_comparison(correct, up, train["TS"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhline(50, color=P.MUTED, lw=1, ls="--")
    ax.errorbar(range(1, 11), [100 * r["acc"] for r in res], [196 * r["se_cluster"] for r in res],
                fmt="o", ms=6, color=P.BLUE, lw=1.6)
    ax.set(xlabel="decile of |RET_1| / 20-day volatility", ylabel="accuracy, % (95% CI)", xticks=range(1, 11),
           title="The 1-day momentum rule is right more often after large moves")
    P.save(fig, "06_momentum_by_move_size")


if __name__ == "__main__":
    structure()
    target()
    lag_signal()
    segments = overlap()
    regimes(segments)
    correlations()
    drift_and_slices()
    path = ROOT / "reports" / "eda_summary.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(path)
