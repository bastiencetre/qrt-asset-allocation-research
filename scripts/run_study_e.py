"""Study E: sample weights, turnover interaction, market state, hierarchical drift. Purged blocks only."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.config import RESULTS, RET, SEED, TURNOVER
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison
from qrtlab.models import LGBM_PARAMS, LGBM_ROUNDS
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold


def date_weight(d):
    return 1 / d.groupby("TS")["TS"].transform("size").to_numpy()


def move_weight(d):
    return np.abs(d["target"] / X.trailing_vol(d)).clip(upper=3).to_numpy()


def turnover_interaction(d):
    vol, rank = X.trailing_vol(d), d.groupby("TS")[TURNOVER].rank(pct=True).fillna(.5) - .5
    return pd.DataFrame({"TURNOVER_RANK": rank, "TURNOVER_X_Z1": rank * d["RET_1"] / vol,
                         "TURNOVER_X_Z5": rank * d[RET[:5]].mean(axis=1) / vol})


def market_state(d):
    z = d["RET_1"] / X.trailing_vol(d)
    g = z.groupby(d["TS"])
    return pd.DataFrame({"MKT_MEAN": g.transform("mean"), "MKT_DISPERSION": g.transform("std"),
                         "MKT_SHARE_UP": (z > 0).groupby(d["TS"]).transform("mean")})


def hierarchical_history(train, rows):
    base = X.nested_history(train, rows)
    zy = (train["target"] / X.trailing_vol(train)).clip(-5, 5)
    group_of = pd.concat([train, rows]).groupby("ALLOCATION")["GROUP"].first()
    group_mean = zy.groupby(train["GROUP"]).mean()
    n = train.groupby("ALLOCATION").size()
    pull = group_of.map(group_mean) * 500 / (n.reindex(group_of.index).fillna(0) + 500)
    return base.assign(ALLOC_DRIFT=base["ALLOC_DRIFT"] + rows["ALLOCATION"].map(pull).to_numpy())


def encode_train(history, train, n_splits=5):
    """Same date partition as `nested_history.encode_train`."""
    codes, dates = pd.factorize(train["TS"])
    part = (np.random.default_rng(SEED).permutation(len(dates)) % n_splits)[codes]
    return pd.concat([history(train[part != k], train[part == k]) for k in range(n_splits)]).loc[train.index]


def ensemble(d, splits, weight=None, extra=None, history=X.nested_history):
    bench, scaled = X.benchmark_features(d), X.scaled_returns(d)
    if extra is not None:
        new = extra(d)
        bench, scaled = pd.concat([bench, new], axis=1), pd.concat([scaled, new], axis=1)
    w = np.ones(len(d)) if weight is None else weight(d)
    raw, sign, total = X.raw_target(d), X.sign_target(d), np.full(len(d), np.nan)
    for tr, va in splits:
        h_tr, h_va = encode_train(history, d[tr]), history(d[tr], d[va])
        wt = w[tr] / w[tr].mean()
        a, b = pd.concat([bench[tr], h_tr], axis=1), pd.concat([bench[va], h_va], axis=1)
        scores = [lgb.train({**LGBM_PARAMS, **p}, lgb.Dataset(a, label=y[tr], weight=wt), LGBM_ROUNDS).predict(b) - c
                  for p, y, c in (({}, raw, 0), ({"objective": "binary"}, sign, .5))]
        a, b = pd.concat([scaled[tr], h_tr], axis=1).fillna(0), pd.concat([scaled[va], h_va], axis=1).fillna(0)
        sc = StandardScaler().fit(a)
        m = LogisticRegression(alpha=1000, max_iter=500).fit(sc.transform(a), sign[tr] > .5, sample_weight=wt)
        scores.append(m.decision_function(sc.transform(b)))
        total[va] = sum(s / s.std() for s in scores)
    return total


def main():
    d = load_train()
    ts, up = d["TS"], (d["target"] > 0).to_numpy()
    splits = list(block_kfold(ts, infer_segments(d), overlap=overlap_matrix(d)))
    variants = {"ensemble": {}, "e1_date_weight": {"weight": date_weight}, "e2_move_weight": {"weight": move_weight},
                "e3_turnover_momentum": {"extra": turnover_interaction}, "e4_market_state": {"extra": market_state},
                "e5_hierarchical_drift": {"history": hierarchical_history}}
    s = {}
    for k, v in variants.items():
        s[k] = ensemble(d, splits, **v)
        print(k, round(((s[k] > 0) == up)[~np.isnan(s[k])].mean() * 100, 3), flush=True)
    ok = ~np.isnan(s["ensemble"])
    hit = {k: ((v > 0) == up)[ok] for k, v in s.items()}
    names = list(variants)[1:]
    cmp_ = {n: paired_comparison(hit[n], hit["ensemble"], ts[ok]) for n in names}
    ph = holm([cmp_[n]["p_value"] for n in names])
    out = {k: cluster_accuracy(h, ts[ok]) for k, h in hit.items()}
    for n, p in zip(names, ph):
        v = cmp_[n]
        out[n] |= {"vs_ensemble": v, "p_holm": p}
        print(f"{n:24s}{out[n]['acc']*100:.3f} {v['diff']*100:+.3f} [{v['ci_low']*100:+.2f},{v['ci_high']*100:+.2f}] p {v['p_value']:.4f} holm {p:.4f}")
        log_experiment({"study": "study_e", "hypothesis": n, "features": "ensemble inputs + one change", "model": n,
            "protocol": "block_purged_v2", "params": {"shrinkage": 500, "logistic_alpha": 1000}, "seed": SEED,
            "fold_scores": [float((((s[n] > 0) == up)[va]).mean()) for _, va in splits],
            "pooled_accuracy": out[n]["acc"], "se_cluster": out[n]["se_cluster"],
            "conclusion": f"{out[n]['acc']*100:.2f}%, {v['diff']*100:+.2f} pt vs ensemble (Holm p={p:.3f})",
            "limitations": "Fixed settings, no search. E3 was suggested by earlier results.",
            "decision": "keep" if v["diff"] > 0 and p < .05 else "reject" if v["diff"] < 0 and p < .05 else "inconclusive"})
    (RESULTS / "study_e__block_purged_v2.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame({"ROW_ID": d["ROW_ID"], **s}).to_parquet(RESULTS / "oof" / "study_e__block_purged_v2.parquet")
    write_table()


if __name__ == "__main__":
    main()
