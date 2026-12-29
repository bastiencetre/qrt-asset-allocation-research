"""Placebo test of the whole pipeline, and reality check over every variant tried."""

import json

import numpy as np
import pandas as pd
from run_study_e import ensemble

from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy
from qrtlab.validation import block_kfold

N_PLACEBO, N_BOOT = 10, 5000
d = load_train()
ts, up = d["TS"], (d["target"] > 0).to_numpy()
codes, dates = pd.factorize(ts)
rng, out = np.random.default_rng(SEED), {}

# Reality check: one column per variant, paired with the benchmark scored on the same folds. Study C kept its first folds.
oof = RESULTS / "oof"
splits = list(block_kfold(ts, infer_segments(d), overlap=overlap_matrix(d)))
scored = np.any([va for _, va in splits], axis=0)
frames = {k: pd.read_parquet(oof / f"study_{k}__block_purged{'' if k == 'c' else '_v2'}.parquet") for k in "abcdefghij"}
first = pd.read_parquet(oof / "study_a__block_purged.parquet")["benchmark"].to_numpy()
bench = frames["a"]["benchmark"].to_numpy()
cols, seen = {}, set()
for k, f in frames.items():
    ref = first if k == "c" else bench
    for name in f.columns.drop(["ROW_ID", "benchmark"], errors="ignore"):
        s = f[name].to_numpy()
        if np.isnan(s[scored]).any():
            raise ValueError(f"unscored rows in {k}:{name}")
        hit = ((s > 0) == up).astype(float) - ((ref > 0) == up)
        key = hit[scored].tobytes()
        if key not in seen:
            seen.add(key)
            cols[f"{k}:{name}"] = hit[scored]
codes_all, (codes, _) = codes, pd.factorize(ts[scored])
n = np.bincount(codes)
sums = np.stack([np.bincount(codes, weights=c) for c in cols.values()], axis=1)
diff = sums.sum(0) / n.sum()
g = len(n)
resid = sums - n[:, None] * diff
se = np.sqrt(g / (g - 1) * (resid**2).sum(0)) / n.sum()
t = np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)
top = np.empty(N_BOOT)
for b in range(N_BOOT):
    w = np.bincount(rng.integers(g, size=g), minlength=g)
    top[b] = ((w @ resid) / (w @ n) / np.where(se > 0, se, np.inf)).max()
best = int(np.argmax(t))
ens = [i for i, k in enumerate(cols) if k == "d:ensemble"][0]
out["reality_check"] = {"n_variants": len(cols), "best": list(cols)[best], "best_diff": float(diff[best]), "best_t": float(t[best]),
                        "critical_t_95": float(np.quantile(top, .95)), "p_best": float((1 + (top >= t[best]).sum()) / (1 + N_BOOT)),
                        "final_ensemble": {"diff": float(diff[ens]), "t": float(t[ens]), "p": float((1 + (top >= t[ens]).sum()) / (1 + N_BOOT))}}
print(out["reality_check"], flush=True)

accs = []
for i in range(N_PLACEBO):
    fake = d.assign(target=d["target"] * (2 * rng.integers(2, size=len(dates)) - 1)[codes_all])
    s = ensemble(fake, splits)
    ok = ~np.isnan(s)
    accs.append(cluster_accuracy(((s > 0) == (fake["target"] > 0).to_numpy())[ok], ts[ok]))
    print("placebo", i, round(accs[-1]["acc"] * 100, 3), "±", round(accs[-1]["se_cluster"] * 100, 3), flush=True)
m = np.array([r["acc"] for r in accs])
out["placebo"] = {"runs": accs, "mean": float(m.mean()), "se_of_mean": float(m.std(ddof=1) / np.sqrt(N_PLACEBO))}
print(out["placebo"]["mean"], out["placebo"]["se_of_mean"])
out["reality_check"]["all_t"] = dict(zip(cols, t.tolist()))
(RESULTS / "sanity.json").write_text(json.dumps(out, indent=1, default=float))
