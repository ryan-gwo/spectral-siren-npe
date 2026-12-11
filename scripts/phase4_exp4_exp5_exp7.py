"""Phase 4 audits for sample-size scaling, systematics, and Exp 7.

The Phase 3 Stage B checkpoint is used as a fixed, calibrated 4D reference
for the scaling and mismatch audits.  Exp 7 is deliberately restricted to a
forward-selection and z_max audit while the Stage C 10D quality gate is closed.
The output records those boundaries instead of presenting an uncalibrated
12D posterior as a scientific result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.models import DeepSetsNPE
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.selection import DetectorSNRModel, PopulationSelectionIntegrator
from spectral_siren_npe.simulator import CatalogSimulator


ROOT = Path(__file__).resolve().parents[1]
PHASE3_CFG = ROOT / "configs" / "phase3_exp2_exp3.yaml"
PHASE4_CFG = ROOT / "configs" / "phase4_exp4_exp5_exp7.yaml"


def _load_stage_b_model(cfg: Mapping[str, Any]):
    prior = STAGE_PRIORS["stage_b"]
    ddir = ROOT / cfg["paths"]["dataset_dir"]
    cdir = ROOT / cfg["paths"]["checkpoint_dir"]
    with h5py.File(ddir / "stage_b_n150_train.h5", "r") as handle:
        train_x = handle["x"][:]
    scfg = cfg["stage_b"]
    mcfg = scfg["model"]
    model = DeepSetsNPE(
        low=prior.low,
        high=prior.high,
        in_dim=4,
        hidden_dim=int(mcfg["hidden_dim"]),
        cond_dim=int(mcfg["cond_dim"]),
        transforms=int(mcfg["transforms"]),
        bins=int(mcfg["bins"]),
        flow_hidden=tuple(int(v) for v in mcfg["flow_hidden"]),
        x_mean=train_x.mean(axis=(0, 1)),
        x_std=train_x.std(axis=(0, 1)),
        transform_mode=str(mcfg["transform_mode"]),
    )
    ckpt = cdir / "stage_b_deepsets_nsf.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, prior


def _posterior_h0(model, x: np.ndarray, n_samples: int, batch_size: int = 16) -> np.ndarray:
    medians = []
    widths = []
    all_samples = []
    model = model.cpu()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32)
            samples, _ = model.sample_posterior(batch, n_samples=n_samples)
            h0 = samples[:, :, 0].cpu().numpy()
            medians.append(np.median(h0, axis=1))
            widths.append(np.quantile(h0, 0.84, axis=1) - np.quantile(h0, 0.16, axis=1))
            all_samples.append(h0)
    return np.concatenate(medians), np.concatenate(widths), np.concatenate(all_samples)


def _coverage_1d(samples: np.ndarray, truth: np.ndarray) -> Dict[str, Any]:
    levels = (0.50, 0.68, 0.90)
    result = {}
    for level in levels:
        lo = (1.0 - level) / 2.0
        hi = 1.0 - lo
        inside = (np.quantile(samples, lo, axis=1) <= truth) & (truth <= np.quantile(samples, hi, axis=1))
        result[f"{int(level * 100)}%"] = {
            "hits": int(inside.sum()),
            "n": int(len(truth)),
            "empirical": float(inside.mean()),
        }
    return result


def _simulate_prior_catalogs(
    sim: CatalogSimulator,
    prior,
    n_catalogs: int,
    n_events: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    theta = prior.sample(rng, n_catalogs).astype(np.float32)
    x = np.empty((n_catalogs, n_events, 4), dtype=np.float32)
    for idx, values in enumerate(theta):
        x[idx] = sim.simulate_catalog(prior.to_param_dict(values), n_events=n_events, rng=rng).astype(np.float32)
    return theta, x


def run_exp4(cfg: Mapping[str, Any], model, prior, sim: CatalogSimulator, out_dir: Path) -> Dict[str, Any]:
    ecfg = cfg["exp4"]
    rng = np.random.default_rng(int(cfg["seed"]))
    n_values = [int(v) for v in ecfg["n_values"]]
    n_catalogs = int(ecfg["n_catalogs"])
    n_post = int(ecfg["n_post_samples"])
    cache_dir = out_dir / "datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    direct: Dict[int, Dict[str, np.ndarray]] = {}
    for n_events in n_values:
        cache = cache_dir / f"exp4_direct_n{n_events}.npz"
        if cache.exists():
            data = np.load(cache)
            theta, x = data["theta"], data["x"]
        else:
            theta, x = _simulate_prior_catalogs(sim, prior, n_catalogs, n_events, rng)
            np.savez_compressed(cache, theta=theta, x=x)
        direct[n_events] = {"theta": theta, "x": x}

    metrics: Dict[str, Any] = {"n_catalogs": n_catalogs, "n_post_samples": n_post, "models": {}}
    med_widths = []
    for n_events in n_values:
        theta = direct[n_events]["theta"]
        med, width, samples = _posterior_h0(model, direct[n_events]["x"], n_post)
        metrics["models"][str(n_events)] = {
            "strategy": "fixed_stage_b_checkpoint_transfer",
            "h0_coverage": _coverage_1d(samples, theta[:, 0]),
            "h0_median_width": float(np.median(width)),
            "h0_median_bias": float(np.median(med - theta[:, 0])),
            "h0_rmse": float(np.sqrt(np.mean((med - theta[:, 0]) ** 2))),
        }
        med_widths.append(float(np.median(width)))

    # Subset recombination audit uses the N=1000 catalogs and the same trained model.
    large = direct[max(n_values)]
    for n_events in n_values[:-1]:
        med, width, samples = _posterior_h0(model, large["x"][:, :n_events], n_post)
        theta = large["theta"]
        metrics["models"][str(n_events)]["subset_recombination"] = {
            "h0_coverage": _coverage_1d(samples, theta[:, 0]),
            "h0_median_width": float(np.median(width)),
            "h0_median_bias": float(np.median(med - theta[:, 0])),
            "direct_minus_subset_width": float(
                metrics["models"][str(n_events)]["h0_median_width"] - np.median(width)
            ),
        }

    slope, intercept = np.polyfit(np.log(n_values), np.log(np.maximum(med_widths, 1e-8)), 1)
    metrics["width_scaling_fit"] = {"slope": float(slope), "intercept": float(intercept)}
    metrics["quality_gate"] = {
        "full_direct_training_vs_subset_recombination": False,
        "reason": "The available calibrated Stage B checkpoint is transferred across N. A separate directly trained checkpoint for every N is required before claiming the Proposal Exp 4 gate.",
    }
    (out_dir / "exp4_scaling.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.loglog(n_values, med_widths, "o-", label="Stage B checkpoint transfer")
    fit = np.exp(intercept) * np.asarray(n_values, dtype=float) ** slope
    ax.loglog(n_values, fit, "--", label=f"fit slope={slope:.2f}")
    ax.set_xlabel("Number of detected events N")
    ax.set_ylabel(r"Median $H_0$ 68% posterior width")
    ax.set_title("Exp 4 sample-size scaling audit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp4_scaling.png", bbox_inches="tight")
    plt.close(fig)
    return metrics


def _simulate_fiducials(sim: CatalogSimulator, params: Mapping[str, float], n_catalogs: int, n_events: int, rng):
    return np.stack([sim.simulate_catalog(params, n_events=n_events, rng=rng).astype(np.float32) for _ in range(n_catalogs)])


def run_exp5(cfg: Mapping[str, Any], model, prior, snr_model, noise, out_dir: Path) -> Dict[str, Any]:
    ecfg = cfg["exp5"]
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    n_catalogs = int(ecfg["n_catalogs"])
    n_events = int(ecfg["n_events"])
    n_post = int(ecfg["n_post_samples"])
    rng = np.random.default_rng(int(cfg["seed"]) + 10)
    base = {
        "H0": 70.0, "mu_m": 35.0, "alpha": 3.4, "kappa": 2.7,
        "lambda_peak": 0.04, "sigma_m": 3.5, "m_min": 5.0, "m_max": 85.0,
        "delta_m": 0.0, "beta_q": 1.1, "omega_m": 0.315, "xi0": 1.0,
    }
    results: Dict[str, Any] = {"n_catalogs": n_catalogs, "n_events": n_events, "evolution": {}, "shape_mismatch": {}}
    for mode in ("linear", "bounded"):
        for gamma in [float(v) for v in ecfg["gamma_values"]]:
            sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0, evolution_mode=mode)
            params = dict(base, gamma_z=gamma)
            x = _simulate_fiducials(sim, params, n_catalogs, n_events, rng)
            med, width, _ = _posterior_h0(model, x, n_post)
            results["evolution"][f"{mode}_gamma_{gamma:+.1f}"] = {
                "mode": mode,
                "gamma_z": gamma,
                "h0_bias_mean": float(np.mean(med - base["H0"])),
                "h0_bias_median": float(np.median(med - base["H0"])),
                "h0_width_median": float(np.median(width)),
            }

    mismatch_specs = {
        "pure_pl": {
            "mass_model_name": "pure_pl",
            "params": {"H0": 70.0, "alpha": 3.4, "kappa": 2.7, "m_min": 5.0, "m_max": 85.0, "delta_m": 0.0, "beta_q": 1.1, "omega_m": 0.315, "xi0": 1.0},
        },
        "bpl_2p": {
            "mass_model_name": "bpl_2p",
            "params": {"H0": 70.0, "alpha1": 1.5, "alpha2": 4.5, "m_break": 30.0, "m_min": 5.0, "m_max": 85.0, "lambda1": 0.08, "mu1": 10.0, "sigma1": 2.0, "lambda2": 0.12, "mu2": 35.0, "sigma2": 4.0, "delta_m": 0.0, "beta_q": 1.1, "kappa": 2.7, "omega_m": 0.315, "xi0": 1.0},
        },
    }
    for name in ecfg["mismatch_models"]:
        spec = mismatch_specs[name]
        sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0, mass_model_name=spec["mass_model_name"])
        x = _simulate_fiducials(sim, spec["params"], n_catalogs, n_events, rng)
        med, width, _ = _posterior_h0(model, x, n_post)
        results["shape_mismatch"][name] = {
            "mass_model": spec["mass_model_name"],
            "h0_bias_mean": float(np.mean(med - 70.0)),
            "h0_bias_median": float(np.median(med - 70.0)),
            "h0_width_median": float(np.median(width)),
            "interpretation": "The Stage B peak model is intentionally evaluated under misspecification. This is a bias audit, not a calibrated posterior claim for the alternative mass model.",
        }
    results["quality_gate"] = {
        "evolution_bias_audit": True,
        "shape_mismatch_audit": True,
        "joint_evolution_recovery_gate": False,
        "reason": "No separately calibrated NPE was trained for the evolving or alternative mass-model parameter spaces.",
    }
    (out_dir / "exp5_systematics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_exp7(cfg: Mapping[str, Any], phase1_audit: Mapping[str, Any], snr_model, out_dir: Path) -> Dict[str, Any]:
    ecfg = cfg["exp7"]
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    integrator = PopulationSelectionIntegrator(cosmo, snr_model, z_max=float(ecfg["z_ceiling"]), n_mc_pool=int(ecfg["n_samples_tail"]), seed=7107)
    base = {
        "H0": 120.0, "mu_m": 45.0, "alpha": 1.5, "kappa": 5.0, "lambda_peak": 0.25,
        "sigma_m": 8.0, "m_min": 3.0, "m_max": 110.0, "delta_m": 0.0,
        "beta_q": 4.0, "omega_m": 0.15,
    }
    tail = {}
    for xi0 in [float(v) for v in ecfg["xi0_values"]]:
        params = dict(base, xi0=xi0)
        tail[str(xi0)] = float(
            integrator.tail_fraction_between(
                params, z_low=float(ecfg["z_audit"]), z_high=float(ecfg["z_ceiling"]),
                n_samples=int(ecfg["n_samples_tail"]), seed=7200 + int(10 * xi0)
            )
        )
    result = {
        "xi0_values": [float(v) for v in ecfg["xi0_values"]],
        "z_audit": float(ecfg["z_audit"]),
        "z_ceiling": float(ecfg["z_ceiling"]),
        "tail_fraction_above_audit_cut": tail,
        "phase1_exp7_tail_gate": phase1_audit.get("gate_assessment", {}).get("tail_gates", {}).get("exp7"),
        "quality_gate": {
            "forward_tail_audit": True,
            "joint_12d_npe_gate": False,
            "real_catalog_gate": False,
            "reason": "Stage C 10D all-model SBC coverage gate is closed, so no uncalibrated Exp 7 posterior or real-catalog representation conclusion is emitted.",
        },
    }
    (out_dir / "exp7_modified_gw_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    cfg = yaml.safe_load(PHASE4_CFG.read_text())
    phase3_cfg = yaml.safe_load(PHASE3_CFG.read_text())
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model, prior = _load_stage_b_model(phase3_cfg)
    snr_model = DetectorSNRModel.from_yaml(phase3_cfg["calibrated_snr_yaml"])
    noise = ObservationNoiseKernel()
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=float(cfg["z_max"]))
    run_exp4(cfg, model, prior, sim, out_dir)
    run_exp5(cfg, model, prior, snr_model, noise, out_dir)
    phase1_path = ROOT / "results" / "phase1" / "zmax_audit.json"
    phase1 = json.loads(phase1_path.read_text()) if phase1_path.exists() else {}
    run_exp7(cfg, phase1, snr_model, out_dir)
    print("Phase 4 audit outputs written to", out_dir)


if __name__ == "__main__":
    main()
