"""Study L: volume-conditioned momentum, own versus peers' moves, shallow trees. `--walk-forward` is for a significant variant only."""

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from run_study_e import encode_train, ensemble

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED, TURNOVER, VOL
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.leadlag import factor_leadlag_by_group
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, walk_forward


def scaled(d):
    vol = X.trailing_vol(d)
    return (d["RET_1"] / vol).clip(-5, 5), d[RET[1:5]].mean(axis=1) / vol, d[RET[5:]].mean(axis=1) / vol


def volume(d):
    z1, z5, _ = scaled(d)
    v1, v5 = d["SIGNED_VOLUME_1"].fillna(0).clip(-5, 5), d[VOL[1:5]].mean(axis=1).fillna(0).clip(-5, 5)
    return pd.DataFrame({"Z1_X_V1": z1 * v1, "Z1_X_ABS_V1": z1 * v1.abs(), "Z5_X_V5": z5 * v5, "Z5_X_ABS_V5": z5 * v5.abs()})


def peers(d):
    """Mean of the group without the row itself, mean of the other groups, and the difference with the group."""
    new = {}
    for label, z in zip(("1", "5"), scaled(d)):
        z = z.fillna(0)
        by_date, by_group_ = z.groupby(d["TS"]), z.groupby([d["TS"], d["GROUP"]])
        s, n, sg, ng = by_date.transform("sum"), by_date.transform("size"), by_group_.transform("sum"), by_group_.transform("size")
        own = (sg - z) / (ng - 1).clip(lower=1)
        new |= {f"PEERS_{label}": own, f"OTHERS_{label}": (s - sg) / (n - ng).clip(lower=1), f"VS_PEERS_{label}": z - own}
    return pd.DataFrame(new)


def shallow(d, splits):
    z1, z5, z20 = scaled(d)
    x = pd.concat([pd.DataFrame({"Z_1": z1, "Z_2_5": z5, "Z_6_20": z20, "DATE_Z_1": z1.groupby(d["TS"]).transform("mean"), "T": d[TURNOVER]}), peers(d)], axis=1)
    y, out = X.sign_target(d), np.full(len(d), np.nan)
    params = {"objective": "binary", "max_depth": 3, "num_leaves": 8, "learning_rate": .03, "min_data_in_leaf": 5000, "lambda_l2": 100,
              "feature_fraction": .5, "bagging_fraction": .5, "bagging_freq": 1, "seed": SEED, "verbosity": -1}
    for tr, va in splits:
        a, b = x[tr].assign(D=encode_train(X.nested_history, d[tr])["ALLOC_DRIFT"]), x[va].assign(D=X.nested_history(d[tr], d[va])["ALLOC_DRIFT"])
        out[va] = lgb.train(params, lgb.Dataset(a, label=y[tr]), 300).predict(b) - .5
    return out


def add_member(total, member, splits):
    """`total` is a sum of standardised scores: adding one more standardised score keeps equal weights."""
    out = np.full(len(total), np.nan)
    for _, va in splits:
        out[va] = total[va] + member[va] / member[va].std()
    return out


def main(wf):
    protocol = "walk_forward_v2" if wf else "block_purged_v2"
    d = load_train()
    ts, up = d["TS"], (d["target"] > 0).to_numpy()
    splits = list((walk_forward if wf else block_kfold)(ts, infer_segments(d), overlap=overlap_matrix(d)))
    s, trees, lead = {"ensemble": ensemble(d, splits)}, shallow(d, splits), np.full(len(d), np.nan)
    for tr, va in splits:
        lead[va] = factor_leadlag_by_group(d[tr], d[va])
    s["l1_volume"] = ensemble(d, splits, extra=volume)
    s["l2_peers"] = ensemble(d, splits, extra=peers)
    s["l3_shallow_trees"] = add_member(s["ensemble"], trees, splits)
    s["l4_all"] = add_member(add_member(ensemble(d, splits, extra=lambda x: pd.concat([volume(x), peers(x)], axis=1)), trees, splits), lead, splits)
    ok = ~np.isnan(s["ensemble"])
    hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
    names = list(s)[1:]
    tests = {n: paired_comparison(hit[n], hit["ensemble"], ts[ok]) for n in names}
    out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
    print("ensemble", round(out["ensemble"]["acc"] * 100, 3), "| alone: trees", round(((trees > 0) == up)[ok].mean() * 100, 3), "lead-lag", round(((lead > 0) == up)[ok].mean() * 100, 3))
    for n, p in zip(names, holm([tests[n]["p_value"] for n in names])):
        v, folds = tests[n], [float(((s[n] > 0) == up)[va].mean()) for _, va in splits]
        out[n] |= {"vs_ensemble": v, "p_holm": p}
        print(f"{n:18s}{out[n]['acc']*100:.3f} {v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] p {v['p_value']:.4f} holm {p:.4f}",
              [round(100 * (f - float(((s['ensemble'] > 0) == up)[va].mean())), 2) for f, (_, va) in zip(folds, splits)])
        log_experiment({"study": "study_l", "hypothesis": n, "features": "ensemble inputs + one change", "model": n, "protocol": protocol,
            "params": {}, "seed": SEED, "fold_scores": folds, "pooled_accuracy": out[n]["acc"], "se_cluster": out[n]["se_cluster"],
            "conclusion": f"{out[n]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
            "limitations": "Repeated look at the walk-forward period." if wf else "About 55 variants already tried on these dates.",
            "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
    (RESULTS / f"study_l__{protocol}.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"ROW_ID": d["ROW_ID"], **s, "trees": trees, "lead": lead}).to_parquet(RESULTS / "oof" / f"study_l__{protocol}.parquet")
    write_table()


if __name__ == "__main__":
    main("--walk-forward" in sys.argv)
