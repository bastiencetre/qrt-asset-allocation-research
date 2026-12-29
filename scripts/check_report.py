"""Check the main numbers of the report and the README against results/. Exit code 1 on a mismatch."""

import json
import sys

from qrtlab.config import RESULTS, ROOT


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def pct(x, n=2):
    return f"{100 * x:.{n}f}"


f, delay, sanity, small = load("finalists_corrected"), load("delay"), load("sanity"), load("study_g__block_purged_v2")
cal, drift, curve = load("diagnostics")["calibration"], load("drift"), load("learning_curve")
mean = lambda v: sum(v) / len(v)  # noqa: E731
report, readme = (ROOT / "reports" / "REPORT.md").read_text(), (ROOT / "README.md").read_text()
expected = {}
for p in ("block_purged_v2", "walk_forward_v2"):
    for m in ("momentum_1d", "benchmark", "h7", "logistic", "ensemble"):
        expected[f"{p} {m}"] = pct(f[p][m]["acc"]) + "%"
    v = f[p]["ensemble"]["vs_benchmark"]
    expected[f"{p} gain"] = f"+{pct(v['diff'])} [{pct(v['ci_low'])}, {pct(v['ci_high'])}]"
wf = delay["walk_forward_v2"]
for m in ("momentum_1d", "momentum_delayed", "five_inputs", "delayed_with_drift", "drift_only", "ensemble"):
    expected[f"delay {m}"] = f"{pct(wf[m]['acc'])}% | {wf[m]['gross_bp']:.2f} ± {wf[m]['gross_bp_se']:.2f} | {wf[m]['gross_sharpe']:.1f}"
expected |= {"g1": pct(small["g1_two_inputs"]["acc"]) + "%", "g2": pct(small["g2_five_inputs"]["acc"]) + "%",
             "placebo": pct(sanity["placebo"]["mean"]) + "%", "slope": f"slope {cal['recalibration_slope']:.2f}",
             "drift agreement": f"{drift['block_agreement_z']['mean_correlation']:.2f}",
             **{f"curve {m} {s}": pct(mean(curve[m][s])) + "%" for m in curve for s in ("0.1", "0.5", "1.0")}}
stab, decay = load("stability"), load("decay")
for name in "ab":
    for r in load(f"study_{name}__block_purged_v2"):
        if name == "a" and r.get("diff") is not None:
            sign = "+" if r["diff"] > 0 else "−"
            expected[f"study a {r['name']}"] = f"| {sign}{pct(abs(r['diff']))} | {r['p_value']:.2f} | {r['p_holm']:.2f} |"
for p in ("block_purged_v2", "walk_forward_v2"):
    gains = [pct(r["gain"]) for r in stab[p]["seeds"]]
    expected[f"seeds {p}"] = f"between {min(gains)} and {max(gains)} pt"
check = sanity["reality_check"]
expected |= {"reality check": f"{check['n_variants']} distinct scores", "reality threshold": f"is {check['critical_t_95']:.1f}", "reality ensemble": f"reaches {check['final_ensemble']['t']:.1f}",
             "dates needed": f"about {round(stab['dates_needed']['n'], -1)} new dates", "decay": f"{abs(decay['trend_all']['points_per_year']):.1f} pt per year"}
costs, checks = load("study_k__walk_forward_v2"), load("study_k_checks")
for k in ("reference__delay_0", "k1_sign__delay_0", "k4_smooth_filtered__delay_0", "reference__delay_1", "k1_sign__delay_1", "k4_smooth_filtered__delay_1", "k5_drift_filtered__delay_1"):
    r = costs[k]["2"]
    b, sign = r["break_even"], "+" if r["net_bp"] > 0 else "−"
    expected[f"cost {k}"] = f"{r['gross_bp']:.2f} | {r['units']:.2f} | {b['bp']:.1f} [{b['low']:.1f}, {b['high']:.1f}] | {sign}{abs(r['net_bp']):.2f} ± {r['se']:.2f}".replace("[-", "[−")
expected |= {"cost alpha": f"alpha {checks['long_only']['alpha_bp']:.2f} bp, t {checks['long_only']['alpha_t']:.1f}",
             "cost runs": f"falls to {checks['runs_of_20_days']['t']:.1f} when", "cost floors": f"falls to {checks['turnover_floor']['0.1']['net_bp']:.2f} and {checks['turnover_floor']['0.2']['net_bp']:.2f} bp"}
flat = " ".join(report.split())
missing = {k: v for k, v in expected.items() if v not in flat}
missing |= {f"README {k}": expected[k] for k in ("g2", "block_purged_v2 benchmark") if expected[k] not in readme}
print(f"{len(expected)} values checked, {len(missing)} missing", missing or "")
sys.exit(bool(missing))
