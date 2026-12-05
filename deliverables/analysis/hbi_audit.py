"""Refine inner HBI integration on fixed holdout cases, preserving the original cache."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits
import yaml

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi import GridHBI2D, summarize_2d_grid_posterior
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.selection import DetectorSNRModel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "deliverables/validation"
CONFIG = ROOT / "configs/stage_a_2d.yaml"
SELECTED = (0, 3, 1)  # first interior, first boundary, and highest recorded H0 W1
EVENT_ORDERS = (
    (7, 5, 10, 20, 21, 24, 12, 321),
    (8, 6, 12, 24, 27, 32, 16, 481),
    (10, 7, 14, 28, 35, 44, 20, 641),
)
EVENT_KWARGS = (
    "n_mc_core", "n_mc_wing", "n_q_nodes", "n_dL_nodes", "n_dL_knots",
    "n_theta_k", "n_rho_k", "n_m1_bins",
)
SELECTION_ORDERS = ((56, 56, 16, 16), (80, 80, 24, 32), (112, 112, 32, 48))


class ChunkedKernel(ObservationNoiseKernel):
    """Keep the existing quadrature and bound memory in the (mass, q) axis."""

    def k_obs(self, x, Mc_det, q, dL_gw, snr_model, n_theta=16, n_rho=20, rho_upper_sigma=6.0):
        rows = [
            super(ChunkedKernel, self).k_obs(
                x, Mc_det[start:start + 32], q[start:start + 32], dL_gw[start:start + 32],
                snr_model, n_theta, n_rho, rho_upper_sigma,
            )
            for start in range(0, len(Mc_det), 32)
        ]
        return np.concatenate(rows, axis=0)


def integrate(h, mu, p):
    return np.trapezoid(np.trapezoid(p, mu, axis=1), h, axis=0)


def compare(h, mu, a, b):
    """Compare normalized densities on exactly the same grid."""
    wa = np.ones_like(h)
    wm = np.ones_like(mu)
    wa[[0, -1]] = wm[[0, -1]] = 0.5
    weights = wa[:, None] * wm[None, :]
    sa, sb = [summarize_2d_grid_posterior(h, mu, p) for p in (a, b)]
    s = sa["H0"]["std"]
    cdf = [
        cumulative_trapezoid(t["marginal_H0"], h, initial=0)
        for t in (sa, sb)
    ]
    return {
        "H0_median_delta": sb["H0"]["median"] - sa["H0"]["median"],
        "H0_median_delta_sigma": (sb["H0"]["median"] - sa["H0"]["median"]) / s,
        "H0_width68_delta": sb["H0"]["width68"] - sa["H0"]["width68"],
        "H0_width68_relative_delta": sb["H0"]["width68"] / sa["H0"]["width68"] - 1,
        "H0_w1_sigma": float(np.trapezoid(np.abs(cdf[0] - cdf[1]), h) / s),
        "joint_jsd_nats": float(jensenshannon((a * weights).ravel(), (b * weights).ravel()) ** 2),
        "joint_total_variation": float(0.5 * integrate(h, mu, np.abs(a - b))),
    }


def normalize(h, mu, logp):
    if not np.isfinite(logp).all():
        raise ValueError("Nonfinite log likelihood on the Stage A grid")
    p = np.exp(logp - logp.max())
    return p / integrate(h, mu, p)


def make_engine(cfg, level):
    return GridHBI2D(
        CosmologyTable(), DetectorSNRModel.from_yaml(ROOT / cfg["calibrated_snr_yaml"]),
        ChunkedKernel(), z_max=cfg["z_max"], n_H0=cfg["hbi"]["n_H0"],
        n_mu=cfg["hbi"]["n_mu"], **dict(zip(EVENT_KWARGS, EVENT_ORDERS[level])),
    )


def single_event_audit(engine, x):
    """Integrate the coupled kernel at the observed-coordinate plug-in, across three events."""
    snr = engine.snr_model
    mc, q, dl = np.exp(x[:, 0]), x[:, 1], np.exp(x[:, 2])
    face = snr.optimal_snr(mc, q, dl, 1)
    indices = np.argsort(face)[[0, len(face) // 2, -1]]
    raw = ObservationNoiseKernel()
    records = []
    for i in indices:
        kernel = [float(raw.k_obs(x[i], mc[i], q[i], dl[i], snr, nt, nr, rho_upper_sigma=tail))
                  for nt, nr, tail in [(24, 12, 6), (32, 16, 6), (44, 20, 6), (160, 40, 8)]]
        records.append({
            "event_index": int(i), "face_on_snr_at_observed_proxy": float(face[i]),
            "q_observed": float(q[i]), "ln_distance_sigma": float(x[i, 3]),
            "K_obs_pointwise": kernel,
        })
    return records


def run_case(cfg, catalog_id, baseline, selection, max_level, temp):
    with threadpool_limits(limits=1):
        h, mu = baseline["H0_grid"], baseline["mu_grid"]
        with h5py.File(ROOT / cfg["dataset_dir"] / "stage_a_n150_test_sbc.h5") as data:
            x = data["x"][catalog_id].astype(np.float64)
            theta = data["theta"][catalog_id].astype(np.float64)
        like = baseline["log_post"]
        base = normalize(h, mu, like)
        prior_norm = float(integrate(h, mu, baseline["post_pdf"]))
        selection_only = [normalize(h, mu, like - len(x) * np.log(p / selection[0]))
                          for p in selection]
        numerators = [base]
        combined = [base]
        times = []
        for level in range(1, max_level + 1):
            target = temp / f"inner_case_{catalog_id}_level_{level}.npz"
            if target.exists():
                with np.load(target) as data:
                    logp = data["logp"]
                    elapsed = float(data["elapsed"])
            else:
                engine = make_engine(cfg, level)
                engine.p_det_grid = selection[0]
                result = engine.evaluate_posterior(x)
                logp, elapsed = result["log_post"], result["elapsed_sec"]
                np.savez_compressed(target, logp=logp, elapsed=elapsed)
            numerators.append(normalize(h, mu, logp))
            combined.append(normalize(h, mu, logp - len(x) * np.log(selection[level] / selection[0])))
            times.append(elapsed)
            print(f"Catalog {catalog_id}, inner level {level}, {elapsed:.1f} s", flush=True)

        summaries = [
            {k: v for k, v in summarize_2d_grid_posterior(h, mu, p).items() if not k.startswith("marginal")}
            for p in combined
        ]
        grid_file = temp / f"refined_case_{catalog_id}.npz"
        np.savez_compressed(grid_file, h=h, mu=mu, base=base, final=combined[-1])
        # Point kernels sample low/median/high proxy SNR for each case. Absolute values
        # at a single latent point can be more sensitive than a normalized catalog posterior.
        engine = make_engine(cfg, 0)
        return {
            "catalog_id": catalog_id, "theta_injected": theta.tolist(),
            "cached_posterior_integral": prior_norm,
            "cached_log_posterior_reconstruction_max_abs": float(np.max(np.abs(base-baseline["post_pdf"]))),
            "refined_posterior_integrals": [float(integrate(h, mu, p)) for p in combined],
            "selection_only_0_to_1": compare(h, mu, selection_only[0], selection_only[1]),
            "selection_only_1_to_2": compare(h, mu, selection_only[1], selection_only[2]),
            "events_only_successive": [compare(h, mu, a, b) for a, b in zip(numerators, numerators[1:])],
            "combined_successive": [compare(h, mu, a, b) for a, b in zip(combined, combined[1:])],
            "combined_0_to_final": compare(h, mu, base, combined[-1]),
            "combined_summary": summaries,
            "point_kernel_checks": single_event_audit(engine, x),
            "inner_recomputation_seconds": times,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--scratch", type=Path, required=True,
                        help="Use a fresh private directory, or resume an identical audit")
    parser.add_argument("--level", type=int, default=2, choices=[1, 2])
    parser.add_argument("--output", type=Path, default=OUT / "hbi_refinement.json")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    path = ROOT / cfg["checkpoint_dir"] / "stage_a_hbi_benchmark_25.pkl"
    with path.open("rb") as stream:
        cache = pickle.load(stream)  # project-generated local checkpoint
    with threadpool_limits(limits=1):
        target = args.scratch / "selection.npz"
        if target.exists():
            with np.load(target) as bank:
                selection = bank["selection"]
        else:
            engine = make_engine(cfg, 0)
            selection = [engine.p_det_grid]
            for orders in SELECTION_ORDERS[1:]:
                selection.append(engine._build_pdet_grid(*orders))
                print(f"Selection orders {orders} evaluated", flush=True)
            selection = np.array(selection)
            np.savez_compressed(target, selection=selection)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [
            pool.submit(run_case, cfg, i, cache["hbi_results"][cache["bench_indices"].index(i)],
                        selection, args.level, args.scratch)
            for i in SELECTED
        ]
        cases = [job.result() for job in pending]
    metrics = {
        "catalogs": cases,
        "outer_grid": cache["grid"],
        "event_quadrature": [dict(zip(EVENT_KWARGS, orders)) for orders in EVENT_ORDERS[:args.level+1]],
        "selection_quadrature": [dict(zip(("z", "m1", "q", "orientation"), orders))
                                 for orders in SELECTION_ORDERS],
        "selection_min_max_each_grid": [[float(p.min()), float(p.max())] for p in selection],
        "max_relative_selection_change_successive": [
            float(np.max(np.abs(b / a - 1))) for a, b in zip(selection, selection[1:])
        ],
        "selection_log_likelihood_correction_ranges_successive": [
            [float(np.min(delta)), float(np.max(delta))]
            for delta in [-cfg["n_events"] * np.log(b/a) for a,b in zip(selection,selection[1:])]
        ],
        "limits": "Fixed prior and likelihood supports, SNR and Gaussian tail cutoffs and cosmology "
                  "tables retained in catalog runs. Point-kernel probe also expands the rho window. "
                  "No refinement over the other 22 benchmarks.",
    }
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
