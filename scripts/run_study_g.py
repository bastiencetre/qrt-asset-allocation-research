"""Study G: how small can the model be? Two- and five-input logistic regressions on purged blocks."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold

d = load_train()
ts, up = d["TS"], (d["target"] > 0).to_numpy()
splits = list(block_kfold(ts, infer_segments(d), overlap=overlap_matrix(d)))
vol = X.trailing_vol(d)
z1 = (d["RET_1"] / vol).clip(-5, 5)
five = pd.DataFrame({"Z_1": z1, "Z_2_5": d[RET[1:5]].mean(axis=1) / vol, "Z_6_20": d[RET[5:]].mean(axis=1) / vol,
                     "DATE_Z_1": z1.groupby(ts).transform("mean")})
inputs = {"g1_two_inputs": ["Z_1"], "g2_five_inputs": list(five)}
s = {"ensemble": pd.read_parquet(RESULTS / "oof" / "study_e__block_purged_v2.parquet")["ensemble"].to_numpy(),
     "benchmark": X.out_of_fold(X.Variant("", ""), d, splits)}
s |= {k: np.full(len(d), np.nan) for k in inputs}
coefs = {k: [] for k in inputs}
for tr, va in splits:
    h_tr, h_va = X.nested_history.encode_train(d[tr])[["ALLOC_DRIFT"]], X.nested_history(d[tr], d[va])[["ALLOC_DRIFT"]]
    for k, c in inputs.items():
        a, b = pd.concat([five.loc[tr, c], h_tr], axis=1), pd.concat([five.loc[va, c], h_va], axis=1)
        sc = StandardScaler().fit(a)
        m = LogisticRegression(alpha=1000, max_iter=500).fit(sc.transform(a), up[tr])
        s[k][va] = m.decision_function(sc.transform(b))
        coefs[k].append(dict(zip([*c, "ALLOC_DRIFT"], m.coef_[0].round(4))))
ok = ~np.isnan(s["ensemble"]) & ~np.isnan(s["benchmark"])
hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
hit["momentum_1d"] = ((d["RET_1"] > 0).to_numpy() == up)[ok]
out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
pairs = [(k, ref) for k in inputs for ref in ("benchmark", "ensemble")]
tests = [paired_comparison(hit[a], hit[b], ts[ok]) for a, b in pairs]
print({k: round(v["acc"] * 100, 2) for k, v in out.items()})
for (k, ref), v, p in zip(pairs, tests, holm([v["p_value"] for v in tests])):
    out[k][f"vs_{ref}"] = {**v, "p_holm": p}
    print(f"{k:16s} vs {ref:10s}{v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] holm {p:.4f}")
for k in inputs:
    out[k]["coefficients"] = coefs[k]
    b, e = out[k]["vs_benchmark"], out[k]["vs_ensemble"]
    log_experiment({"study": "study_g", "hypothesis": k, "features": ", ".join([*inputs[k], "ALLOC_DRIFT"]), "model": "logistic",
        "protocol": "block_purged_v2", "params": {"alpha": 1000}, "seed": SEED,
        "fold_scores": [float((((s[k] > 0) == up)[va]).mean()) for _, va in splits], "pooled_accuracy": out[k]["acc"], "se_cluster": out[k]["se_cluster"],
        "conclusion": f"{out[k]['acc']*100:.2f}%, {b['diff']*100:+.2f} pt vs benchmark (Holm p={b['p_holm']:.3f}), {e['diff']*100:+.2f} pt vs ensemble (Holm p={e['p_holm']:.3f})",
        "limitations": "Suggested by an error analysis on overlapping data.", "decision": "inconclusive" if b["p_holm"] >= .05 else "keep" if b["diff"] > 0 else "reject"})
    print(k, coefs[k][0], coefs[k][-1])
(RESULTS / "study_g__block_purged_v2.json").write_text(json.dumps(out, indent=1, default=float))
pd.DataFrame({"ROW_ID": d["ROW_ID"], **{k: s[k] for k in inputs}}).to_parquet(RESULTS / "oof" / "study_g__block_purged_v2.parquet")
write_table()
