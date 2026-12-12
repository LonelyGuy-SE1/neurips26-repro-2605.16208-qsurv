"""Thin runner around the authors' simulation.py for one (scenario, model, seed) cell.

Why this exists:
  * simulation.py's evaluate_model uses np.trapz, removed in numpy>=2.0. We install
    np.trapezoid under that name at import time so the authors' code runs unmodified.
  * We need one JSON per cell (clean to fan out over Modal / resume).

The actual training + evaluation is 100% the authors' code path: we exec
simulation.py with the same argv the authors document in the README.
"""
import argparse
import json
import os
import platform
import runpy
import sys
import time

import numpy as np

if not hasattr(np, "trapz"):  # numpy >= 2.0
    np.trapz = np.trapezoid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--censoring_rate", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tmp_csv = args.out + ".csv"
    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

    sys.argv = [
        "simulation.py",
        "--scenario", args.scenario,
        "--models", args.model,
        "--n_runs", "1",
        "--base_seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--n_train", str(args.n_train),
        "--n_test", str(args.n_test),
        "--censoring_rate", str(args.censoring_rate),
        "--output", tmp_csv,
    ]

    t0 = time.time()
    summary_error = None
    try:
        runpy.run_path("simulation.py", run_name="__main__")
    except Exception as exc:  # noqa: BLE001
        # simulation.py prints a mean±std summary table at the very end; with a single
        # model/seed pandas 3 drops the all-NaN 'std' column and the table raises KeyError.
        # The CSV is written before that, so tolerate the failure as long as the row exists.
        import pandas as pd
        if os.path.exists(tmp_csv) and len(pd.read_csv(tmp_csv)) >= 1:
            summary_error = f"{type(exc).__name__}: {exc}"
        else:
            raise
    wall = time.time() - t0

    import pandas as pd
    df = pd.read_csv(tmp_csv)
    rec = df.iloc[-1].to_dict()
    rec = {k: (float(v) if isinstance(v, (np.floating, float, np.integer, int)) else v)
           for k, v in rec.items()}
    rec.update({
        "scenario": args.scenario,
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "n_train": args.n_train,
        "n_test": args.n_test,
        "censoring_rate": args.censoring_rate,
        "wall_seconds_total": wall,
        "summary_print_error": summary_error,
        "numpy_version": np.__version__,
        "host": platform.node(),
        "cpu_count": os.cpu_count(),
        "torch_threads": int(__import__("torch").get_num_threads()),
        "cpu_alloc": os.environ.get("QSURV_CPU_ALLOC", "unknown"),
    })
    with open(args.out, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
