"""Study J: persistence measured inside the 20-day window. `--walk-forward` is for a significant variant only."""

import json
import sys

import numpy as np
import pandas as pd
from run_study_e import ensemble

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, walk_forward


def recent_persistence(d):
    r = d[RET].to_numpy()
    return pd.Series(np.nanmean(r[:, :-1] * r[:, 1:], axis=1) / np.maximum(np.nanmean(r**2, axis=1), 1e-12), index=d.index)


def own(d):
    p, z = recent_persistence(d), d["RET_1"] / X.trailing_vol(d)
    return pd.DataFrame({"PERSIST": p, "PERSIST_X_Z1": p * z})


def group(d):
    z = d["RET_1"] / X.trailing_vol(d)
    p = recent_persistence(d).groupby([d["TS"], d["GROUP"]]).transform("mean")
    return pd.DataFrame({"GROUP_PERSIST": p, "GROUP_PERSIST_X_Z1": p * z})


def both(d):
    return pd.concat([own(d), group(d)], axis=1)


def main(wf):
    protocol = "walk_forward_v2" if wf else "block_purged_v2"
    d = load_train()
    ts, up = d["TS"], (d["target"] > 0).to_numpy()
    splits = list((walk_forward if wf else block_kfold)(ts, infer_segments(d), overlap=overlap_matrix(d)))
    s = {"ensemble": ensemble(d, splits), "j1_own": ensemble(d, splits, extra=own), "j2_group": ensemble(d, splits, extra=group),
         "j3_both": ensemble(d, splits, extra=both)}
    ok = ~np.isnan(s["ensemble"])
    hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
    names = list(s)[1:]
    cmp_ = {n: paired_comparison(hit[n], hit["ensemble"], ts[ok]) for n in names}
    out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
    print("ensemble", round(out["ensemble"]["acc"] * 100, 3))
    for n, p in zip(names, holm([cmp_[n]["p_value"] for n in names])):
        v = cmp_[n]
        folds = [float((((s[n] > 0) == up)[va]).mean()) for _, va in splits]
        out[n] |= {"vs_ensemble": v, "p_holm": p}
        print(f"{n:12s}{out[n]['acc']*100:.3f} {v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] p {v['p_value']:.4f} holm {p:.4f}",
              [round(100 * (f - float((((s['ensemble'] > 0) == up)[va]).mean())), 2) for f, (_, va) in zip(folds, splits)])
        log_experiment({"study": "study_j", "hypothesis": n, "features": "ensemble inputs + recent persistence", "model": n, "protocol": protocol,
            "params": {}, "seed": SEED, "fold_scores": folds, "pooled_accuracy": out[n]["acc"], "se_cluster": out[n]["se_cluster"],
            "conclusion": f"{out[n]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
            "limitations": "Repeated look at the walk-forward period." if wf else "Suggested by a descriptive analysis of the same data.",
            "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
    (RESULTS / f"study_j__{protocol}.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / f"study_j__{protocol}.parquet")
    write_table()


if __name__ == "__main__":
    main("--walk-forward" in sys.argv)
