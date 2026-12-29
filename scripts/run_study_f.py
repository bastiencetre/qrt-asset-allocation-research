"""Study F: persistence that differs by group. Exploratory, purged blocks only."""

import json

import numpy as np
import pandas as pd
from run_study_b import logistic
from run_study_e import ensemble

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold


def group_momentum(d):
    vol, out = X.trailing_vol(d), {}
    z1, z5 = d["RET_1"] / vol, d[RET[:5]].mean(axis=1) / vol
    for g in (1, 2, 3, 4):
        i = (d["GROUP"] == g).astype(float)
        out |= {f"IS_G{g}": i, f"G{g}_X_Z1": i * z1, f"G{g}_X_Z5": i * z5}
    return pd.DataFrame(out)


d = load_train()
ts, up = d["TS"], (d["target"] > 0).to_numpy()
splits = list(block_kfold(ts, infer_segments(d), overlap=overlap_matrix(d)))
H, V = X.nested_history, X.Variant
s = {"h7": X.out_of_fold(V("", "", fold_features=H), d, splits),
     "log": X.out_of_fold(V("", "", target=X.sign_target, params={"objective": "binary"}, fold_features=H), d, splits),
     "lin": X.out_of_fold(V("", "", features=X.scaled_returns, target=X.sign_target, fit_predict=logistic, fold_features=H), d, splits)}
x, group, by_group = X.scaled_returns(d), d["GROUP"].to_numpy(), np.full(len(d), np.nan)
for tr, va in splits:
    h_tr, h_va = H.encode_train(d[tr]), H(d[tr], d[va])
    a, b = pd.concat([x[tr], h_tr], axis=1), pd.concat([x[va], h_va], axis=1)
    part = np.empty(va.sum())
    for g in np.unique(group):
        i, j = group[tr] == g, group[va] == g
        if j.any():  # a group can be absent from an early block
            part[j] = logistic(a[i], X.sign_target(d[tr])[i], b[j])
    by_group[va] = part
s["lin_by_group"] = by_group


def mix(*names):
    out = np.full(len(d), np.nan)
    for _, va in splits:
        out[va] = sum(s[k][va] / s[k][va].std() for k in names)
    return out


s |= {"ensemble": mix("h7", "log", "lin"), "f1_logistic_by_group": mix("h7", "log", "lin_by_group"),
      "f2_group_momentum": ensemble(d, splits, extra=group_momentum)}
ok = ~np.isnan(s["ensemble"])
hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
names = ["f1_logistic_by_group", "f2_group_momentum"]
cmp_ = {k: paired_comparison(hit[k], hit["ensemble"], ts[ok]) for k in names}
out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
print({k: round(v["acc"] * 100, 2) for k, v in out.items()})
for k, p in zip(names, holm([cmp_[k]["p_value"] for k in names])):
    v = cmp_[k]
    out[k] |= {"vs_ensemble": v, "p_holm": p}
    print(f"{k:24s}{v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] holm {p:.4f}")
    log_experiment({"study": "study_f", "hypothesis": k, "features": "ensemble inputs + group interactions", "model": k,
        "protocol": "block_purged_v2", "params": {"logistic_alpha": 1000}, "seed": SEED,
        "fold_scores": [float((((s[k] > 0) == up)[va]).mean()) for _, va in splits], "pooled_accuracy": out[k]["acc"],
        "se_cluster": out[k]["se_cluster"], "conclusion": f"{out[k]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
        "limitations": "Suggested by an error analysis on overlapping data.",
        "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / "study_f__block_purged_v2.parquet")
(RESULTS / "study_f__block_purged_v2.json").write_text(json.dumps(out, indent=1, default=float))
write_table()
