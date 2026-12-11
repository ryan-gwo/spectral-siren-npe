"""Compute matched-catalog posterior slice sensitivity for the Exp 7 z=8-to-10 tail audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase1_setup_and_exp1 import _posterior_stats
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi_mcmc import MCMCHBI
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS, make_prior
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.simulator import CatalogSimulator


ROOT = Path(__file__).resolve().parents[1]
N_EVENTS = 150
SEED = 5169


def main():
    cosmo = CosmologyTable()
    snr = DetectorSNRModel.from_yaml(ROOT / "configs/o4a_selection_calibrated.yaml")
    noise = ObservationNoiseKernel()
    params = STAGE_PRIORS["exp7_modified_gw"].to_param_dict([120, 45, 1.5, 5.0, 0.25, 8.0, 3.0, 110.0, 0.0, 4.0, 0.15, 0.3])
    observed = CatalogSimulator(cosmo, snr, noise, z_max=10).simulate_catalog(params, N_EVENTS, np.random.default_rng(SEED))
    bounds = {"H0": (40.0, 120.0), "xi0": (0.3, 3.0)}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
    audit = {"seed": SEED, "n_events": N_EVENTS, "generative_parameters": params,
             "description": "One-dimensional fixed-nuisance deterministic HBI slices for the same high-signal simulation",
             "tolerance_sigma": 0.02, "slices": {}}
    for name, ax in zip(bounds, axes):
        grid = np.linspace(*bounds[name], 361)
        prior = make_prior(f"exp7_tail_{name}_slice", {name: bounds[name]}, overrides=params)
        records = {}
        for ceiling in (8.0, 10.0):
            engine = MCMCHBI(cosmo, snr, noise, prior, z_max=ceiling, interpolate_variable_cosmology=True)
            prepared = engine.precompute_event_nodes(observed)
            direct = MCMCHBI(cosmo, snr, noise, prior, z_max=ceiling)
            differences = [abs(engine.log_likelihood_and_ess([val], prepared)[0] - direct.log_likelihood_and_ess([val], prepared)[0])
                           for val in grid[::90]]
            if not np.isfinite(differences).all() or max(differences) >= 0.001:
                raise ValueError(f"Grid interpolation missed the deterministic likelihood tolerance: {differences}")
            log_p = np.array([engine.log_likelihood_and_ess([val], prepared)[0] for val in grid])
            weights = np.exp(log_p - np.max(log_p))
            density = weights / np.trapezoid(weights, grid)
            median, width, sd = _posterior_stats(grid, density)
            records[str(ceiling)] = {"median": median, "width68": width, "sd": sd,
                                     "max_loglikelihood_difference_to_direct_inversion": max(differences)}
            print(f"{name} z_max={ceiling:.0f} finished", flush=True)
            ax.plot(grid, density, label=rf"$z_{{\max}}={ceiling:.0f}$")
        small, large = records["8.0"], records["10.0"]
        drifts = {key: abs(small[key] - large[key]) / large["sd"] for key in ("median", "width68")}
        audit["slices"][name] = {"posterior_by_ceiling": records, "change_in_sigma": drifts,
                                  "tolerance_pass": all(x < audit["tolerance_sigma"] for x in drifts.values())}
        print(name, drifts, flush=True)
        ax.set(xlabel=r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]" if name == "H0" else r"$\Xi_0$", ylabel="Conditional density")
        ax.legend()
    out = ROOT / "results/phase4_full"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "exp7_zmax_drift.png", dpi=180)
    (out / "exp7_zmax_drift.json").write_text(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
