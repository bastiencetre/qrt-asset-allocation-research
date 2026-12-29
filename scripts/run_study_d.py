"""Study D: variance reduction, lead-lag and a small network on top of the corrected ensemble."""

import json
import sys

import numpy as np
import pandas as pd
from run_study_b import logistic
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.leadlag import factor_leadlag
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, walk_forward


def network(a, y, b):
    net = MLPClassifier((32,), alpha=10.0, batch_size=4096, learning_rate_init=1e-3, max_iter=15, random_state=SEED)
    m = make_pipeline(StandardScaler(), net)
    return m.fit(a.fillna(0).clip(-50, 50), y > .5).predict_proba(b.fillna(0).clip(-50, 50))[:, 1] - .5


def main(wf: bool) -> None:
    protocol = "walk_forward_v2" if wf else "block_purged_v2"
    d = load_train()
    ts, up = d["TS"], (d["target"] > 0).to_numpy()
    splits = list((walk_forward if wf else block_kfold)(ts, infer_segments(d), overlap=overlap_matrix(d)))
    H, V, B = X.nested_history, X.Variant, {"objective": "binary"}
    sub = {"bagging_fraction": .5, "bagging_freq": 1, "feature_fraction": .5}
    s = {"h7": X.out_of_fold(V("", "", fold_features=H), d, splits),
         "h7_log_loss": X.out_of_fold(V("", "", target=X.sign_target, params=B, fold_features=H), d, splits),
         "logistic": X.out_of_fold(V("", "", features=X.scaled_returns, target=X.sign_target, fit_predict=logistic, fold_features=H), d, splits),
         "network": X.out_of_fold(V("", "", features=X.scaled_returns, target=X.sign_target, fit_predict=network, fold_features=H), d, splits)}
    print("members done", flush=True)
    s["bag_mse"] = np.mean([X.out_of_fold(V("", "", fold_features=H, params={**sub, "seed": k}), d, splits) for k in range(5)], axis=0)
    s["bag_log"] = np.mean([X.out_of_fold(V("", "", target=X.sign_target, fold_features=H, params={**B, **sub, "seed": k}), d, splits) for k in range(5)], axis=0)
    s["leadlag"] = np.full(len(d), np.nan)
    for tr, va in splits:
        s["leadlag"][va] = factor_leadlag(d[tr], d[va])

    def mix(*names):
        out = np.full(len(d), np.nan)
        for _, va in splits:
            out[va] = sum(s[n][va] / s[n][va].std() for n in names)
        return out

    s["ensemble"] = mix("h7", "h7_log_loss", "logistic")
    bag = ("bag_mse", "bag_log", "logistic")
    s |= {"d1_bagged": mix(*bag), "d2_bagged_leadlag": mix(*bag, "leadlag"),
          "d3_network": mix("h7", "h7_log_loss", "logistic", "network"), "d4_all": mix(*bag, "leadlag", "network")}
    ok = ~np.isnan(s["h7"])
    hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
    names = ["d1_bagged", "d2_bagged_leadlag", "d3_network", "d4_all"]
    cmp_ = {n: paired_comparison(hit[n], hit["ensemble"], ts[ok]) for n in names}
    ph = holm([cmp_[n]["p_value"] for n in names])
    out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
    print({k: round(r["acc"] * 100, 2) for k, r in out.items()})
    for n, p in zip(names, ph):
        v = cmp_[n]
        out[n] |= {"vs_ensemble": v, "p_holm": p}
        print(f"{n:20s}{out[n]['acc']*100:.3f} {v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] holm {p:.4f}")
        log_experiment({"study": "study_d", "hypothesis": n, "features": "benchmark_53 + history + lead-lag", "model": n, "protocol": protocol,
            "params": {"subsampling": sub, "seeds": 5, "network": "32 units, alpha 10"}, "seed": SEED,
            "fold_scores": [float((((s[n] > 0) == up)[va]).mean()) for _, va in splits], "pooled_accuracy": out[n]["acc"], "se_cluster": out[n]["se_cluster"],
            "conclusion": f"{out[n]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
            "limitations": "Repeated look at the walk-forward period." if wf else "Fixed settings, no search.",
            "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
    (RESULTS / f"study_d__{protocol}.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / f"study_d__{protocol}.parquet")
    write_table()


if __name__ == "__main__":
    main("--walk-forward" in sys.argv)
