"""How much does window overlap inflate the benchmark score, and how noisy is a 120-date test?

Two questions, one model (official LightGBM, untouched hyper-parameters):
1. score versus block length and purge, all else equal;
2. distribution of the score of a 120-date sample, given out-of-fold predictions.
Requires results/oof/baselines.parquet (scripts/run_baselines.py).
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qrtlab import plotting as P
from qrtlab.chronology import infer_segments
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, cluster_bootstrap, paired_comparison
from qrtlab.features import benchmark_features
from qrtlab.models import lightgbm_mse
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, row_kfold

PUBLIC_BENCHMARK = 0.5079
N_TEST_DATES = 120

P.use_style()
d = load_train()
x, y, ts = benchmark_features(d), d["target"].to_numpy(), d["TS"]
up, seg = y > 0, infer_segments(d)
out: dict = {"protocols": []}
CONFIGS = [("row K-fold (same date on both sides)", None, None), ("shuffled dates", 1, 0), ("5-day blocks", 5, 0),
           ("20-day blocks", 20, 0), ("60-day blocks", 60, 0), ("60-day blocks + purge", 60, 20),
           ("250-day blocks", 250, 0), ("250-day blocks + purge", 250, 20), ("contiguous folds + purge", 0, 20)]
correct = {}
for label, block, purge in CONFIGS:
    splits = row_kfold(ts) if block is None else block_kfold(ts, seg, block=block or None, purge=purge)
    score, folds, n_train = np.full(len(d), np.nan), [], []
    for tr, va in splits:
        score[va] = lightgbm_mse(x[tr], y[tr], x[va])
        folds.append(float(((score[va] > 0) == up[va]).mean()))
        n_train.append(int(ts[tr].nunique()))
    ok = ~np.isnan(score)
    c = np.where(ok, (score > 0) == up, np.nan)
    correct[label] = c
    r = cluster_accuracy(c[ok], ts[ok])
    out["protocols"].append({"label": label, "block": block, "purge": purge, **r, "fold_scores": folds,
                             "fold_std": float(np.std(folds, ddof=1)), "min_train_dates": min(n_train)})
    print(f"{label:40s} {r['acc']:.4f} ± {r['se_cluster']:.4f} fold sd {np.std(folds, ddof=1):.4f}", flush=True)
    log_experiment({
        "hypothesis": "Overlapping 20-day windows across shuffled dates inflate the validation score.",
        "features": "benchmark_53", "protocol": label, "model": "lightgbm", "params": {"official": True},
        "seed": SEED, "fold_scores": folds, "pooled_accuracy": r["acc"], "se_cluster": r["se_cluster"],
        "conclusion": f"Pooled accuracy {r['acc']*100:.2f}% with {min(n_train)}+ training dates.",
        "limitations": "One model only; purging also removes training data.", "decision": "reference"})
write_table()

a, b = correct["shuffled dates"], correct["contiguous folds + purge"]
ok = ~np.isnan(a) & ~np.isnan(b)
out["shuffled_minus_purged"] = paired_comparison(a[ok], b[ok], ts[ok])
a = correct["row K-fold (same date on both sides)"]
ok = ~np.isnan(a) & ~np.isnan(correct["shuffled dates"])
out["row_minus_shuffled_dates"] = paired_comparison(a[ok], correct["shuffled dates"][ok], ts[ok])

# Test-size noise, from walk-forward out-of-fold predictions.
oof = pd.read_parquet(RESULTS / "oof" / "baselines.parquet")
rng, sims = np.random.default_rng(SEED), {}
for proto in ("block_purged", "walk_forward"):
    s = oof[f"{proto}__lightgbm"].to_numpy()
    m = ~np.isnan(s)
    g = pd.Series(((s > 0) == up)[m]).groupby(ts[m].to_numpy()).agg(["sum", "size"]).to_numpy()
    for n in (N_TEST_DATES, N_TEST_DATES // 2):
        pick = rng.integers(len(g), size=(20000, n))
        acc = g[pick, 0].sum(1) / g[pick, 1].sum(1)
        sims[proto, n] = acc
        out[f"test_noise_{proto}_{n}_dates"] = {
            "mean": acc.mean(), "sd": acc.std(), "q05": np.quantile(acc, .05), "q95": np.quantile(acc, .95),
            "prob_below_public_benchmark": float((acc <= PUBLIC_BENCHMARK).mean())}
# Dependence beyond the date: cluster by half-year blocks of the inferred order.
s = oof["block_purged__lightgbm"].to_numpy()
m = ~np.isnan(s)
block = ts.map(seg.set_index("TS").eval("segment * 1000 + position // 126")).to_numpy()
c = ((s > 0) == up)[m]
out["se_by_cluster"] = {"date": cluster_accuracy(c, ts[m])["se_cluster"],
                        "half_year": cluster_accuracy(c, block[m])["se_cluster"],
                        "date_bootstrap": float(cluster_bootstrap(c, ts[m]).std())}
# Is the edge over the one-line rule robust to a coarser cluster?
edge = [(o > 0) == up for o in (oof["block_purged__lightgbm"], oof["block_purged__momentum_1d"])]
out["lightgbm_minus_momentum"] = {name: paired_comparison(edge[0][m], edge[1][m], k[m])
                                  for name, k in (("date", ts.to_numpy()), ("half_year", block))}
(RESULTS / "validation_study.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: v for k, v in out.items() if k != "protocols"}, indent=1, default=float))

fig, ax = plt.subplots(figsize=(8, 4))
base = json.loads((RESULTS / "baselines.json").read_text())["scores"]
wf = next(r for r in base if r["protocol"] == "walk_forward" and r["model"] == "lightgbm")
rows = out["protocols"] + [{"label": "walk-forward + purge", **wf}]
for i, r in enumerate(rows):
    ax.errorbar(r["acc"] * 100, i, xerr=196 * r["se_cluster"], fmt="o", ms=7, color=P.BLUE, lw=1.8)
ax.axvline(PUBLIC_BENCHMARK * 100, color=P.ORANGE, lw=1.6)
ax.text(PUBLIC_BENCHMARK * 100 + .03, -.75, "public score 50.79", color=P.MUTED, va="center")
ax.set_yticks(range(len(rows)), [r["label"] for r in rows])
ax.set_ylim(len(rows) - .5, -1.2)
ax.set(xlabel="accuracy, % (95% CI, clustered by date)", title="Official LightGBM under ten validation protocols")
P.save(fig, "07_validation_protocols")

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(sims["walk_forward", 120] * 100, 80, density=True, color=P.BLUE, alpha=.85)
ax.axvline(PUBLIC_BENCHMARK * 100, color=P.ORANGE, lw=2)
ax.text(PUBLIC_BENCHMARK * 100 - .06, ax.get_ylim()[1] * .96, "public score 50.79", color=P.MUTED, ha="right", va="top")
ax.set(xlabel="accuracy on 120 randomly drawn dates, % (walk-forward predictions)", ylabel="density",
       title="One model, many possible 120-date tests")
P.save(fig, "08_test_noise")
