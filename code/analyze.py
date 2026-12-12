"""Aggregate the per-cell JSONs into the reproduction table and verdict.

Usage: python analyze.py <raw_dir> [--out results]
"""
import argparse
import glob
import json
import math
import os

import numpy as np

MODELS = ["qsurv", "coxcc", "coxtime", "nnetsurv", "soden_adjoint"]
LABEL = {"qsurv": "QSurv", "coxcc": "CoxCC", "coxtime": "CoxTime",
         "nnetsurv": "NnetSurv", "soden_adjoint": "SODEN"}
DISTS = ["exponential", "weibull", "gamma", "gompertz", "lognormal", "loglogistic"]

# Paper Table 1 / Table 4 (mean, std), 20 seeds. hazard L1, train seconds.
PAPER = {
    "exponential": {"coxcc": (0.1775, 0.0410), "coxtime": (0.1775, 0.0422),
                    "nnetsurv": (0.3830, 0.0438), "soden_adjoint": (0.0330, 0.0138),
                    "qsurv": (0.0352, 0.0164),
                    "time": {"coxcc": 5.3210, "coxtime": 6.7244, "nnetsurv": 2.4345,
                             "soden_adjoint": 87.9615, "qsurv": 6.0749}},
    "weibull": {"coxcc": (0.1576, 0.0322), "coxtime": (0.1182, 0.0207),
                "nnetsurv": (0.2383, 0.0254), "soden_adjoint": (0.0272, 0.0119),
                "qsurv": (0.0282, 0.0139),
                "time": {"coxcc": 5.0815, "coxtime": 6.6068, "nnetsurv": 2.4946,
                         "soden_adjoint": 124.1380, "qsurv": 5.7566}},
    "gamma": {"coxcc": (0.9012, 0.0921), "coxtime": (0.5661, 0.1769),
              "nnetsurv": (0.7249, 0.0370), "soden_adjoint": (0.1716, 0.0901),
              "qsurv": (0.1718, 0.0859),
              "time": {"coxcc": 4.6292, "coxtime": 6.3100, "nnetsurv": 2.2909,
                       "soden_adjoint": 149.9774, "qsurv": 6.2316}},
    "gompertz": {"coxcc": (0.1713, 0.0262), "coxtime": (0.1890, 0.0549),
                 "nnetsurv": (0.2921, 0.0276), "soden_adjoint": (0.0262, 0.0174),
                 "qsurv": (0.0258, 0.0180),
                 "time": {"coxcc": 4.4591, "coxtime": 5.9313, "nnetsurv": 1.9610,
                          "soden_adjoint": 82.9457, "qsurv": 5.3545}},
    "lognormal": {"coxcc": (0.1235, 0.0248), "coxtime": (0.1114, 0.0294),
                  "nnetsurv": (0.1938, 0.0219), "soden_adjoint": (0.0462, 0.0183),
                  "qsurv": (0.0457, 0.0185),
                  "time": {"coxcc": 5.8264, "coxtime": 7.8568, "nnetsurv": 2.8560,
                           "soden_adjoint": 243.5298, "qsurv": 8.0038}},
    "loglogistic": {"coxcc": (0.1621, 0.0210), "coxtime": (0.1266, 0.0242),
                    "nnetsurv": (0.3290, 0.0525), "soden_adjoint": (0.0517, 0.0295),
                    "qsurv": (0.0491, 0.0291),
                    "time": {"coxcc": 4.3939, "coxtime": 5.8667, "nnetsurv": 2.3401,
                             "soden_adjoint": 131.3422, "qsurv": 5.7363}},
}


def load(raw_dir):
    cells = {}
    for f in sorted(glob.glob(os.path.join(raw_dir, "*.json"))):
        if "__ERROR" in f:
            continue
        with open(f) as fh:
            r = json.load(fh)
        if r.get("error"):
            continue
        cells[(r["scenario"], r["model"], int(r["seed"]))] = r
    return cells


def welch(a, b):
    """Welch t statistic for difference of means (a minus b)."""
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    se = math.sqrt(va + vb) if (va + vb) > 0 else 1e-12
    return ma - mb, (ma - mb) / se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cells = load(args.raw_dir)
    seeds_seen = sorted({k[2] for k in cells})
    print(f"{len(cells)} cells, seeds={len(seeds_seen)}: {seeds_seen}")

    stats = {}
    for d in DISTS:
        for m in MODELS:
            rows = [r for (dd, mm, s), r in cells.items() if dd == d and mm == m]
            if not rows:
                continue
            l1 = np.array([r["l1_hazard"] for r in rows])
            tt = np.array([r["train_time"] for r in rows])
            # Per-cell aggregates are MEANS over that cell's seeds (std = sample std).
            # The 20-seed timing table and every label downstream say mean, not median.
            stats[(d, m)] = dict(n=len(rows), l1_mean=float(l1.mean()), l1_std=float(l1.std(ddof=1)),
                                 l1_wall_std_all=float(l1.std()), time_mean=float(tt.mean()),
                                 time_std=float(tt.std(ddof=1)), l1=l1, time=tt)

    per_dist = {}
    verdict_rows = []
    for d in DISTS:
        if (d, "qsurv") not in stats:
            continue
        q = stats[(d, "qsurv")]
        three = {m: stats[(d, m)] for m in ("coxcc", "coxtime", "nnetsurv") if (d, m) in stats}
        best3_model = min(three, key=lambda m: three[m]["l1_mean"])
        b = three[best3_model]
        gap = b["l1_mean"] - q["l1_mean"]
        pooled = math.sqrt((q["l1_std"] ** 2 + b["l1_std"] ** 2) / 2)
        diff, t = welch(b["l1"], q["l1"])
        s = stats.get((d, "soden_adjoint"))
        row = {
            "qsurv_l1": round(q["l1_mean"], 4), "qsurv_std": round(q["l1_std"], 4),
            "coxcc_l1": round(stats[(d, "coxcc")]["l1_mean"], 4) if (d, "coxcc") in stats else None,
            "coxtime_l1": round(stats[(d, "coxtime")]["l1_mean"], 4) if (d, "coxtime") in stats else None,
            "nnetsurv_l1": round(stats[(d, "nnetsurv")]["l1_mean"], 4) if (d, "nnetsurv") in stats else None,
            "best_of_three": LABEL[best3_model],
            "best_of_three_l1": round(b["l1_mean"], 4),
            "gap_vs_best3": round(gap, 4),
            "pooled_std": round(pooled, 4),
            "gap_in_pooled_std": round(gap / pooled, 2) if pooled > 0 else None,
            "welch_t_vs_best3": round(t, 2),
            "ratio_best3_over_qsurv": round(b["l1_mean"] / q["l1_mean"], 2),
            "qsurv_time_s": round(q["time_mean"], 2),
        }
        if s:
            dq = s["l1_mean"] - q["l1_mean"]
            sp = math.sqrt((q["l1_std"] ** 2 + s["l1_std"] ** 2) / 2)
            _, ts = welch(s["l1"], q["l1"])
            row.update({
                "soden_l1": round(s["l1_mean"], 4), "soden_std": round(s["l1_std"], 4),
                "soden_minus_qsurv": round(dq, 4),
                "soden_diff_in_pooled_std": round(abs(dq) / sp, 2) if sp > 0 else None,
                "welch_t_qsurv_vs_soden": round(ts, 2),
                "soden_time_s": round(s["time_mean"], 2),
                "speed_ratio_soden_over_qsurv": round(s["time_mean"] / q["time_mean"], 1),
            })
        # paper-side reference
        p = PAPER[d]
        row["paper_qsurv"] = p["qsurv"][0]
        row["paper_best3"] = min(p[m][0] for m in ("coxcc", "coxtime", "nnetsurv"))
        row["paper_soden"] = p["soden_adjoint"][0]
        row["paper_speed_ratio"] = round(p["time"]["soden_adjoint"] / p["time"]["qsurv"], 1)
        # verdict flags
        row["flag_qsurv_beats_best3_by_1std"] = bool(gap > pooled)
        if s:
            row["flag_qsurv_within_1std_of_soden"] = bool(abs(dq) <= sp)
            row["flag_soden_10x_slower"] = bool(s["time_mean"] / q["time_mean"] >= 10)
        per_dist[d] = row
        verdict_rows.append(row)

    # paper vs ours aggregate
    qm = np.mean([stats[(d, "qsurv")]["l1_mean"] for d in DISTS if (d, "qsurv") in stats])
    print("\n%-12s %8s %8s %8s %8s %8s %8s %8s" % ("dist", "QSurv", "SODEN", "best3", "gap/psd", "ratio", "t_speed", "p_SODEN"))
    for d, r in per_dist.items():
        print("%-12s %8.4f %8s %8.4f %8.2f %8.2f %8s %8s" % (
            d, r["qsurv_l1"], f"{r.get('soden_l1', float('nan')):.4f}", r["best_of_three_l1"],
            r["gap_in_pooled_std"], r["ratio_best3_over_qsurv"],
            f"{r.get('speed_ratio_soden_over_qsurv', float('nan')):.1f}",
            f"{r.get('soden_l1', float('nan')):.4f}"))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary_stats.json"), "w") as f:
        json.dump({d: {m: {k: v for k, v in s.items() if k not in ("l1", "time")}
                       for (dd, m), s in stats.items() if dd == d} for d in DISTS}, f, indent=2)
    with open(os.path.join(args.out, "per_distribution.json"), "w") as f:
        json.dump(per_dist, f, indent=2)
    print(f"\nwrote {args.out}/summary_stats.json and per_distribution.json")


if __name__ == "__main__":
    main()
