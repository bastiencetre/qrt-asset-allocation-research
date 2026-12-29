"""Study H: empirical Bayes shrinkage and drift of neighbours in turnover. Purged blocks only."""

import json

import numpy as np
import pandas as pd
from run_study_e import ensemble

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, SEED, TURNOVER
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold


def _scaled(train):
    vol = X.trailing_vol(train)
    return (train["target"] / vol).clip(-5, 5), (train["RET_1"] / vol).clip(-5, 5)


def empirical_bayes_history(train, rows):
    zy, z1 = _scaled(train)
    out = {}
    for name, v in (("ALLOC_DRIFT", zy), ("ALLOC_PERSISTENCE", z1 * zy)):
        g = v.groupby(train["ALLOCATION"]).agg(["mean", "var", "count"])
        big = g[g["count"] >= 100]
        centre = big["mean"].mean() if name == "ALLOC_PERSISTENCE" else 0.0
        true_var = max(((big["mean"] - centre) ** 2 - big["var"] / big["count"]).mean(), 1e-8)
        k = big["var"].mean() / true_var
        table = centre + (g["mean"] - centre) * g["count"] / (g["count"] + k)
        out[name] = rows["ALLOCATION"].map(table).fillna(centre).to_numpy()
    return pd.DataFrame(out, index=rows.index)


def neighbour_history(train, rows, k=6):
    base = X.nested_history(train, rows)
    zy, _ = _scaled(train)
    g = pd.DataFrame({"a": train["ALLOCATION"], "z": zy, "t": train[TURNOVER]}).groupby("a").agg(z=("z", "sum"), n=("z", "count"), t=("t", "median"))
    drift, t = (g["z"] / (g["n"] + 500)).to_numpy(), np.log10(g["t"].fillna(0).to_numpy() + 1e-4)
    gap = np.abs(t[:, None] - t[None])
    np.fill_diagonal(gap, np.inf)
    near = pd.Series(drift[np.argsort(gap, axis=1, kind="stable")[:, :k]].mean(axis=1), index=g.index)
    return base.assign(NEIGHBOUR_DRIFT=rows["ALLOCATION"].map(near).fillna(0).to_numpy())


def main():
    d = load_train()
    ts, up = d["TS"], (d["target"] > 0).to_numpy()
    splits = list(block_kfold(ts, infer_segments(d), overlap=overlap_matrix(d)))
    s = {"ensemble": pd.read_parquet(RESULTS / "oof" / "study_e__block_purged_v2.parquet")["ensemble"].to_numpy()}
    s |= {"h1_empirical_bayes": ensemble(d, splits, history=empirical_bayes_history),
          "h2_turnover_neighbours": ensemble(d, splits, history=neighbour_history)}
    ok = ~np.isnan(s["ensemble"])
    hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
    names = list(s)[1:]
    cmp_ = {n: paired_comparison(hit[n], hit["ensemble"], ts[ok]) for n in names}
    out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
    for n, p in zip(names, holm([cmp_[n]["p_value"] for n in names])):
        v = cmp_[n]
        out[n] |= {"vs_ensemble": v, "p_holm": p}
        print(f"{n:24s}{out[n]['acc']*100:.3f} {v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] holm {p:.4f}")
        log_experiment({"study": "study_h", "hypothesis": n, "features": "ensemble inputs, other allocation history", "model": n,
            "protocol": "block_purged_v2", "params": {"neighbours": 6}, "seed": SEED,
            "fold_scores": [float((((s[n] > 0) == up)[va]).mean()) for _, va in splits], "pooled_accuracy": out[n]["acc"], "se_cluster": out[n]["se_cluster"],
            "conclusion": f"{out[n]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
            "limitations": "Suggested by a descriptive analysis of the same data.",
            "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
    (RESULTS / "study_h__block_purged_v2.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / "study_h__block_purged_v2.parquet")
    write_table()


if __name__ == "__main__":
    main()
