# Spectral Siren Cosmology with Simulation-Based Inference (`spectral-siren-npe`)

Forward physical modeling, same-protocol Hierarchical Bayesian Inference (HBI), and Neural Posterior Estimation (NPE) for binary black hole spectral siren cosmology ($H_0$, $\Omega_m$, $\Xi_0$, and BBH population parameters), benchmarked on simulations and audited on GWTC-4.0.

## Environment Setup

```bash
uv venv --python /Users/ryan/miniforge3/bin/python3.12 .venv
uv pip install --python .venv/bin/python numpy scipy torch astropy h5py scikit-learn xgboost matplotlib zuko emcee corner pytest pyyaml tqdm requests
uv pip install --python .venv/bin/python --no-deps -e .
```

## Phase 1 Verification & Execution

```bash
.venv/bin/python -m pytest -v tests/
.venv/bin/python scripts/phase1_setup_and_exp1.py
```
