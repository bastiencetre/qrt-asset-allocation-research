"""Study C: lead-lag and allocation-specific memory. Use --walk-forward for the confirmation only."""

import json
import sys

import numpy as np
import pandas as pd
from run_study_b import logistic

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.leadlag import factor_leadlag, own_memory
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, walk_forward

wf = "--walk-forward" in sys.argv
protocol = "walk_forward" if wf else "block_purged"
d = load_train()
seg = infer_segments(d)
splits = list((walk_forward if wf else block_kfold)(d["TS"], seg))
up, ts = (d["target"] > 0).to_numpy(), d["TS"].to_numpy()
H, V = X.allocation_history, X.Variant
members = {
    "h7": V("", "", fold_features=H),
    "h7_log_loss": V("", "", target=X.sign_target, params={"objective": "binary"}, fold_features=H),
    "logistic": V("", "", features=X.scaled_returns, target=X.sign_target, fit_predict=logistic, fold_features=H),
}
s = {k: X.out_of_fold(v, d, splits) for k, v in members.items()}
for name, f in (("c1_leadlag", factor_leadlag), ("c2_own_memory", own_memory)):
    s[name] = np.full(len(d), np.nan)
    for tr, va in splits:
        s[name][va] = f(d[tr], d[va])


def mix(*names):
    out = np.full(len(d), np.nan)
    for _, va in splits:
        out[va] = sum(s[n][va] / s[n][va].std() for n in names)
    return out


base = tuple(members)
s["ensemble"] = mix(*base)
s["c3_ensemble_leadlag"] = mix(*base, "c1_leadlag")
s["c4_ensemble_both"] = mix(*base, "c1_leadlag", "c2_own_memory")
ok = ~np.isnan(s["h7"])
hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
names = ["c1_leadlag", "c2_own_memory", "c3_ensemble_leadlag", "c4_ensemble_both"]
tests = [paired_comparison(hit[n], hit["ensemble"], ts[ok]) for n in names]
out = {"ensemble": cluster_accuracy(hit["ensemble"], ts[ok])}
print("ensemble", round(out["ensemble"]["acc"] * 100, 3))
for n, t, p in zip(names, tests, holm([t["p_value"] for t in tests])):
    folds = [float((((s[n] > 0) == up)[va]).mean()) for _, va in splits]
    out[n] = {**cluster_accuracy(hit[n], ts[ok]), "vs_ensemble": t, "p_holm": p, "fold_scores": folds}
    print(f"{n:22s} {out[n]['acc']*100:.3f} diff {t['diff']*100:+.3f} [{t['ci_low']*100:+.2f},{t['ci_high']*100:+.2f}] holm {p:.4f}", np.round(folds, 4))
    log_experiment({"study": "study_c", "hypothesis": n, "features": "lagged factors", "model": n, "protocol": protocol,
                    "params": {"n_factors": 10, "alpha": 500}, "seed": SEED, "fold_scores": folds,
                    "pooled_accuracy": out[n]["acc"], "se_cluster": out[n]["se_cluster"],
                    "conclusion": f"{out[n]['acc']*100:.2f}%, {t['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
                    "limitations": "Second look at the walk-forward period." if wf else "Fixed settings, no search.",
                    "decision": "keep" if t["diff"] > 0 and p < .05 else "reject" if t["diff"] < 0 and p < .05 else "inconclusive"})
(RESULTS / f"study_c__{protocol}.json").write_text(json.dumps(out, indent=1, default=float))
pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / f"study_c__{protocol}.parquet")
write_table()
