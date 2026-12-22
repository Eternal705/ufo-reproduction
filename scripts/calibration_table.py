"""Join the probe readings (half-life and area under the curve) with the network measures and rank-correlate.

Usage: calibration_table.py <repo_dir>
Reads  results/calibration/network_measures.csv and the probe CSVs.
Writes results/calibration/probe_vs_measures.csv and prints Spearman correlations.
"""
import csv, glob, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1])
R = ROOT / "results"
TAG = {"learned": "scheduled", "fixed": "updates0", "plain": "plain"}


def patterns(seed, kind, state, task):
    t = TAG[kind]
    if seed == "01":
        if task == "add":
            # grok-time and kept-on networks were first probed for 200 steps only; calibration/add400 holds
            # the same probes re-run to 400 steps (identical up to step 200, checked by the half-lives).
            return {"grok": [f"calibration/add400/probe_add_seed01-{t}-grok_lr0.1*.csv"],
                    "kepton": [f"calibration/add400/probe_add_seed01-{t}-84k_lr0.1*.csv"],
                    "released": [f"cont84k_ufooff/probe_forgetting_seed01-{t}-ufooff-84k_lr0.1*.csv"],
                    "long": ["cont140k/probe_forgetting_seed01-plain-140k_lr0.1*.csv"]}[state]
        return {"grok": [f"compat/probe_mul_seed01-{t}-grok_lr0.1*.csv"],
                "kepton": [f"compat/probe_mul_seed01-{t}-84k_lr0.1*.csv"],
                "released": [f"compat/probe_mul_seed01-{t}-ufooff-84k_lr0.1*.csv"],
                "long": ["compat/probe_mul_seed01-plain-140k_lr0.1*.csv"]}[state]
    T = "81000"
    return {"grok": [f"seed02/probe_{task}_seed02-{t}-grok_lr0.1*.csv"],
            "kepton": [f"seed02/probe_{task}_seed02-{t}-{T}_lr0.1*.csv"],
            "released": [f"seed02/probe_{task}_seed02-{t}-ufooff-{T}_lr0.1*.csv"],
            "long": [f"seed02/probe_{task}_seed02-plain-137000_lr0.1*.csv"]}[state]


def read_probe(path):
    rows = list(csv.DictReader(open(path)))
    steps = np.array([int(r["probe_step"]) for r in rows]); acc = np.array([float(r["division_val_acc"]) for r in rows])
    return int(rows[0]["probe_seed"]), steps, acc


def summarize(seed, kind, state, task):
    by_seed = {}
    for pat in patterns(seed, kind, state, task):
        for f in sorted(glob.glob(str(R / pat))):
            ps, steps, acc = read_probe(f)
            by_seed[ps] = (steps, acc)          # duplicates of probe seed 0 under two names collapse here
    hls, aucs, nonmono = [], [], 0
    for steps, acc in by_seed.values():
        below = np.nonzero(acc < 50)[0]
        hls.append(float(steps[below[0]]) if len(below) else float(steps[-1]) + 1)   # censored: ">last" stored as last+1
        if steps[-1] >= 400:
            aucs.append(float(np.trapezoid(acc, steps) / steps[-1]))                   # mean accuracy over the probe
        if len(below) and (acc[below[0]:] >= 50).any():
            nonmono += 1                                                             # re-crosses 50% after first crossing
    return (np.median(hls) if hls else np.nan, np.mean(aucs) if aucs else np.nan, len(by_seed), nonmono)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 4:
        return np.nan, int(ok.sum())
    rank = lambda x: np.argsort(np.argsort(x)).astype(float) if len(set(x)) == len(x) else _avg_rank(x)
    ra, rb = _avg_rank(a[ok]), _avg_rank(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1]), int(ok.sum())


def _avg_rank(x):
    order = np.argsort(x); ranks = np.empty(len(x)); ranks[order] = np.arange(len(x))
    for v in set(x.tolist()):
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


measures = {r["network"]: r for r in csv.DictReader(open(R / "calibration/network_measures.csv"))}
out = []
for name, m in measures.items():
    seed, kind, state = name[4:6], name.split("-")[1], name.split("-")[2]
    row = {"network": name}
    for task in ("add", "mul"):
        hl, auc, n, nm = summarize(seed, kind, state, task)
        row[f"halflife_{task}"] = hl; row[f"auc_{task}"] = round(auc, 2) if auc == auc else ""
        row[f"n_{task}"] = n; row[f"nonmonotone_{task}"] = nm
    row.update({k: v for k, v in m.items() if k != "network"})
    row["margin_over_outnorm"] = float(m["margin_mean"]) / float(m["norm_output"])
    out.append(row)

with (R / "calibration/probe_vs_measures.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

print(f"{'network':26s} {'hl_add':>7s} {'hl_mul':>7s} {'auc_add':>8s} {'auc_mul':>8s} {'pr_mlp1':>8s} {'normOut':>8s} {'margin':>7s} {'p0.1acc':>8s}")
for r in out:
    print(f"{r['network']:26s} {r['halflife_add']:7.0f} {r['halflife_mul']:7.0f} {str(r['auc_add']):>8s} {str(r['auc_mul']):>8s} "
          f"{float(r['pr_mlp1']):8.1f} {float(r['norm_output']):8.0f} {float(r['margin_mean']):7.1f} {float(r['perturb0.1_acc']):8.1f}")

cols = ["step", "val_loss", "margin_mean", "margin_min", "margin_over_outnorm", "norm_total", "norm_output",
        "pr_mlp0", "pr_mlp1", "fourier_embed_top5", "fourier_output_top5", "perturb0.05_acc", "perturb0.1_acc", "perturb0.2_acc"]
f = lambda k: [float(r[k]) if r[k] != "" else np.nan for r in out]
print("\nSpearman rank correlation with the probe (n networks in brackets)")
print(f"{'measure':22s} {'hl_add':>12s} {'hl_mul':>12s} {'auc_add':>12s} {'auc_mul':>12s}")
for c in cols:
    cells = []
    for t in ("halflife_add", "halflife_mul", "auc_add", "auc_mul"):
        rho, n = spearman(f(c), f(t)); cells.append(f"{rho:+.2f} [{n}]")
    print(f"{c:22s} " + " ".join(f"{x:>12s}" for x in cells))
print("\nprobe summaries against each other")
for a, b in (("halflife_add", "auc_add"), ("halflife_mul", "auc_mul"), ("halflife_add", "halflife_mul"), ("auc_add", "auc_mul")):
    rho, n = spearman(f(a), f(b)); print(f"{a:14s} vs {b:14s} {rho:+.2f} [{n}]")
print("non-monotone curves (re-cross 50% after first crossing):",
      {r["network"]: (r["nonmonotone_add"], r["nonmonotone_mul"]) for r in out if r["nonmonotone_add"] or r["nonmonotone_mul"]})
