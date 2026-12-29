"""Baselines and official benchmark under three validation protocols (one common comparison).

Writes out-of-fold scores to results/oof/, a summary to results/baselines.json, and logs one
experiment per (model, protocol). Run with --no-log to leave the registry untouched.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from qrtlab import models as M
from qrtlab.chronology import infer_segments
from qrtlab.config import RESULTS, SEED
from qrtlab.data import load_train
from qrtlab.evaluation import cluster_accuracy, holm, paired_comparison, sign_flip_test
from qrtlab.features import benchmark_features
from qrtlab.tracking import log_experiment, write_table
from qrtlab.validation import block_kfold, date_kfold, walk_forward

HYPOTHESES = {
    "majority": "The positive class is frequent enough to be a non-trivial reference.",
    "random": "Sanity check: a coin flip must score 50%.",
    "momentum_1d": "The last daily return persists (positive lag-1 autocorrelation).",
    "reversal_1d": "The last daily return reverts.",
    "momentum_20d": "The 20-day average return persists.",
    "ridge": "Official linear benchmark on 53 features.",
    "ridge_scaled": "Standardising features makes the ridge penalty meaningful.",
    "logistic": "Modelling the sign directly beats modelling the return.",
    "lightgbm": "Official boosted-tree benchmark captures non-linearities beyond ridge.",
}


def main(log: bool) -> None:
    d = load_train()
    x, y, ts = benchmark_features(d), d["target"].to_numpy(), d["TS"]
    up = y > 0
    seg = infer_segments(d)
    rng = np.random.default_rng(SEED)
    rules = {
        "random": rng.random(len(d)) - 0.5,
        "momentum_1d": d["RET_1"].to_numpy(),
        "reversal_1d": -d["RET_1"].to_numpy(),
        "momentum_20d": x["AVERAGE_PERF_20"].to_numpy(),
    }
    protocols = {
        "date_kfold": list(date_kfold(ts)),
        "block_purged": list(block_kfold(ts, seg)),
        "walk_forward": list(walk_forward(ts, seg)),
    }
    out, oofs = [], {}
    for pname, splits in protocols.items():
        covered = np.any([va for _, va in splits], axis=0)
        for name in HYPOTHESES:
            start, score = time.time(), np.full(len(d), np.nan)
            for tr, va in splits:
                if name == "majority":
                    score[va] = up[tr].mean() - 0.5
                elif name in rules:
                    score[va] = rules[name][va]
                else:
                    score[va] = M.MODELS[name](x[tr], y[tr], x[va])
            correct = (score > 0) == up
            oofs[pname, name] = score
            stats = cluster_accuracy(correct[covered], ts[covered])
            out.append({
                "protocol": pname, "model": name, **stats,
                "fold_scores": [float(correct[va].mean()) for _, va in splits],
                "share_predicted_up": float((score[covered] > 0).mean()),
                "runtime_s": round(time.time() - start, 1),
            })
            print(f"{pname:13s} {name:13s} {stats['acc']:.4f} ± {stats['se_cluster']:.4f}", flush=True)
    # Every model against the one-line rule, purged blocks.
    tests = []
    covered = ~np.isnan(oofs["block_purged", "lightgbm"])
    c = {m: ((oofs["block_purged", m] > 0) == up)[covered] for m in HYPOTHESES}
    pairs = [(m, "momentum_1d") for m in ("ridge", "ridge_scaled", "logistic", "lightgbm")]
    pairs += [("lightgbm", "ridge"), ("momentum_1d", "majority")]
    for a, b in pairs:
        r = paired_comparison(c[a], c[b], ts[covered])
        r["p_sign_flip"] = sign_flip_test(c[a], c[b], ts[covered])
        tests.append({"a": a, "b": b, **r})
    for t, p in zip(tests, holm([t["p_value"] for t in tests])):
        t["p_holm"] = float(p)
        print(f"{t['a']} - {t['b']}: {t['diff']*100:+.2f} pt "
              f"[{t['ci_low']*100:+.2f}, {t['ci_high']*100:+.2f}] p_holm={p:.2g}")
    (RESULTS / "oof").mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({f"{p}__{m}": s for (p, m), s in oofs.items()})
    frame.insert(0, "ROW_ID", d["ROW_ID"])
    frame.to_parquet(RESULTS / "oof" / "baselines.parquet")
    (RESULTS / "baselines.json").write_text(json.dumps({"scores": out, "paired_tests": tests}, indent=1))
    if log:
        ref = {(r["protocol"], r["model"]): r["acc"] for r in out}
        for r in out:
            m, p = r["model"], r["protocol"]
            delta = (r["acc"] - ref[p, "momentum_1d"]) * 100
            log_experiment({
                "hypothesis": HYPOTHESES[m], "model": m, "protocol": p, "seed": SEED,
                "features": "none" if m in ("majority", "random") else
                            ("raw returns" if m in rules else "benchmark_53"),
                "params": {**M.LGBM_PARAMS, "rounds": M.LGBM_ROUNDS} if m == "lightgbm" else
                          {"ridge": {"alpha": 1}, "ridge_scaled": {"alpha": 1000},
                           "logistic": {"alpha": 1000}}.get(m, {}),
                "fold_scores": r["fold_scores"], "pooled_accuracy": r["acc"],
                "se_cluster": r["se_cluster"], "runtime_s": r["runtime_s"],
                "oof_path": f"results/oof/baselines.parquet::{p}__{m}",
                "conclusion": f"Pooled accuracy {r['acc']*100:.2f}% (clustered SE {r['se_cluster']*100:.2f}), "
                              f"{delta:+.2f} pt versus the 1-day momentum rule.",
                "limitations": "No tuning. Error bars cluster by date only; the edge is concentrated "
                               "in the oldest part of the sample.",
                "decision": "reject" if m == "reversal_1d" else "reference",
            })
        write_table()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-log", action="store_true")
    main(log=not parser.parse_args().no_log)
