# QSurv: A Scalable Nonparametric Continuous-Time Survival Model through Numerical Quadrature (arXiv:2605.16208)

On six synthetic survival distributions, QSurv attains instantaneous-hazard L1 error several times lower than CoxCC, CoxTime, and NnetSurv, within one standard deviation of SODEN, while training 14-30x faster than SODEN.

Result: verified.

## Reproduce

Install the pinned environment from `env/requirements.lock`, clone the upstream code at the pinned commit, then run the entrypoint.

```bash
pip install -r env/requirements.lock
git clone https://github.com/hyungrok-do/qsurv upstream
git -C upstream checkout cf454544e9acfba80968f26ef89a70fbed994b86
modal run code/modal_app.py --seeds 0,100,...,1900
```

Outputs: `results/verdict.json` and `results/per_distribution.json`.

Compute: 1 CPU core, 16 GB memory per run; T4 GPU x1 (16 GB) for extension

- https://huggingface.co/spaces/Lonelyguyse1/neurips26-repro-2605.16208-qsurv
- https://huggingface.co/datasets/Lonelyguyse1/neurips26-repro-trace-2605.16208-qsurv
