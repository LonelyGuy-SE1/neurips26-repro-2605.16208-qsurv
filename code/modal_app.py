"""Modal app: full QSurv synthetic simulation sweep (paper 2605.16208, Table 1/4).

Each cell = (distribution, model, seed) -> one JSON in the Modal Volume.
Training/evaluation is the authors' own simulation.py (pinned commit
cf454544e9acfba80968f22ef89a70fbed994b86), invoked through run_one.py.

Usage (from the repo dir):
    modal run modal_app.py --scenarios weibull,gamma --seeds 0 --models qsurv,coxcc
    modal run modal_app.py --seeds 0,100,...,1900
    modal volume get qsurv-sim-results raw ./results/raw

The same function/flavor (cpu=1, 16 GB) is used for every model so the
QSurv-vs-SODEN wall-clock ratio is measured on identical hardware. Override
with QSURV_CPU.
"""
import json
import os
import subprocess
import sys
import time

import modal

APP_NAME = "qsurv-sim"
VOLUME_NAME = "qsurv-sim-results"
REMOTE_CODE = "/root/qsurv"
REMOTE_RESULTS = "/results"

CODE_DIR = os.path.dirname(os.path.abspath(__file__))

# vCPU allocation per container. The paper's SODEN fits are dominated by a
# single-threaded dopri5/adjoint ODE solve, so at cpu=4 Modal charges 4x for the
# same wall clock. We run EVERY model on the same allocation so the QSurv-vs-SODEN
# ratio is measured on identical hardware; see logs/modal_pilot_cpu1.log and
# trace/agent-trace.log for the cpu=1 vs cpu=4 pilot numbers.
CPU_CORES = int(os.environ.get("QSURV_CPU", "1"))
TAG = f"cpu{CPU_CORES}"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Pinned dependency set (see env/requirements.lock). torch from the CPU wheel index
# so we never download the CUDA build.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "numpy==2.4.6",
        "pandas==3.1.2",
        "scipy==1.17.1",
        "matplotlib==3.11.2",
        "joblib==1.6.0",
        "tqdm==4.70.1",
        "scikit-learn==1.9.1",
        "scikit-survival==0.28.0",
        "lifelines==0.30.0",
        "pycox==0.3.0",
        "torchdiffeq==0.2.5",
        "openpyxl==3.1.5",
    )
    .add_local_dir(CODE_DIR, remote_path=REMOTE_CODE, ignore=["toy_output", "__pycache__", "*.csv", "*.json"])
)


@app.function(
    image=image,
    cpu=CPU_CORES,
    memory=16384,
    timeout=60 * 60 * 3,
    volumes={REMOTE_RESULTS: volume},
    max_containers=48,
)
def run_cell(scenario: str, model: str, seed: int, epochs: int = 200):
    """One (distribution, model, seed) cell. Idempotent: skips if JSON already present."""
    out_dir = os.path.join(REMOTE_RESULTS, TAG)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{scenario}__{model}__{seed}.json")
    if os.path.exists(out):
        with open(out) as f:
            return json.load(f)

    env = dict(os.environ)
    env.update({"MPLBACKEND": "Agg", "OMP_NUM_THREADS": str(CPU_CORES),
                "MKL_NUM_THREADS": str(CPU_CORES), "QSURV_CPU_ALLOC": str(CPU_CORES)})
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "run_one.py",
         "--scenario", scenario, "--model", model, "--seed", str(seed),
         "--epochs", str(epochs), "--out", out],
        cwd=REMOTE_CODE, env=env, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        err = {"scenario": scenario, "model": model, "seed": seed, "error": True,
               "returncode": proc.returncode, "stdout": proc.stdout[-4000:],
               "stderr": proc.stderr[-4000:], "container_wall": time.time() - t0}
        with open(out.replace(".json", "__ERROR.json"), "w") as f:
            json.dump(err, f, indent=2)
        volume.commit()
        raise RuntimeError(f"{scenario}/{model}/{seed} failed rc={proc.returncode}: {proc.stderr[-1500:]}")

    volume.commit()
    with open(out) as f:
        rec = json.load(f)
    rec["container_wall"] = time.time() - t0
    return rec


@app.local_entrypoint()
def main(scenarios: str = "", seeds: str = "", models: str = "", epochs: int = 200,
         pilot: bool = False):
    all_scen = ["exponential", "weibull", "gamma", "lognormal", "gompertz", "loglogistic"]
    all_models = ["qsurv", "coxcc", "coxtime", "nnetsurv", "soden_adjoint"]
    # Paper's seed schedule: base_seed = 0,100,...,1900 with n_runs=20 (see simulation.py).
    all_seeds = [i * 100 for i in range(20)]

    scen = [s for s in (scenarios.split(",") if scenarios else all_scen) if s]
    mods = [m for m in (models.split(",") if models else all_models) if m]
    seeds_l = [int(s) for s in (seeds.split(",") if seeds else all_seeds) if s != ""]

    if pilot:
        scen = ["weibull", "gamma"]
        seeds_l = [0]

    cells = [(s, m, d, epochs) for s in scen for m in mods for d in seeds_l]
    print(f"launching {len(cells)} cells: {len(scen)} dists x {len(mods)} models x {len(seeds_l)} seeds")
    t0 = time.time()
    results = list(run_cell.starmap(cells, return_exceptions=True))

    ok = [r for r in results if isinstance(r, dict) and not r.get("error")]
    bad = [r for r in results if not isinstance(r, dict) or r.get("error")]
    print(f"done in {time.time() - t0:.1f}s: {len(ok)} ok, {len(bad)} failed")
    for b in bad[:10]:
        print("FAILED:", b if not isinstance(b, dict) else (b.get("scenario"), b.get("model"), b.get("seed")))
    if ok:
        for m in mods:
            sel = [r for r in ok if r["model"] == m]
            if sel:
                tt = sorted(r["train_time"] for r in sel)
                print(f"  {m:14s} n={len(sel):3d} train_time median={tt[len(tt)//2]:.1f}s")
