"""Phase 1 Execution Script: O4a Calibration, z_max Audit, Exp 1 & Apple M4 Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import time
from typing import Any, Dict, List, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import torch
import torch.nn as nn
import yaml
import zuko

from spectral_siren_npe.cosmology import C_KM_S, CosmologyTable
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import (
    STAGE_PRIORS,
    PowerLawPeakMassModel,
    RedshiftRateModel,
    chirp_mass,
    m1_from_chirp_mass,
)
from spectral_siren_npe.selection import (
    DetectorSNRModel,
    PopulationSelectionIntegrator,
    compute_lvk_pdet_on_population,
    fit_to_o4a_injections,
    load_o4a_injections,
)
from spectral_siren_npe.simulator import CatalogSimulator, simulate_dataset_hdf5


plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def inspect_and_write_o4a_manifest(hdf_path: Path, out_manifest: Path) -> Dict[str, Any]:
    with h5py.File(hdf_path, "r") as f:
        attrs = {}
        for k, v in f.attrs.items():
            if isinstance(v, bytes):
                attrs[k] = v.decode("utf-8")
            elif isinstance(v, np.ndarray):
                attrs[k] = [x.decode("utf-8") if isinstance(x, bytes) else x for x in v.tolist()]
            else:
                attrs[k] = v.item() if hasattr(v, "item") else v
        events = f["events"]
        fields = list(events.dtype.names)
        n_rows = int(events.shape[0])
        m1 = events["mass1_source"][:]
        m2 = events["mass2_source"][:]
        bbh_mask = (m1 >= 3.0) & (m2 >= 3.0) & (m1 <= 130.0)
        searches = [str(s) for s in attrs.get("searches", [])]
        far = np.min(np.stack([events[f"{s}_far"][:] for s in searches], axis=0), axis=0)
        det_all_1yr = int(np.sum(far < 1.0))
        det_bbh_1yr = int(np.sum((far < 1.0) & bbh_mask))
        det_bbh_025yr = int(np.sum((far < 0.25) & bbh_mask))

    manifest = {
        "hdf_path": str(hdf_path),
        "attrs": attrs,
        "n_events_recorded": n_rows,
        "n_bbh_recorded": int(np.sum(bbh_mask)),
        "n_detected_all_far_lt_1yr": det_all_1yr,
        "n_detected_bbh_far_lt_1yr": det_bbh_1yr,
        "n_detected_bbh_far_lt_025yr": det_bbh_025yr,
        "fields_count": len(fields),
        "sample_fields": fields[:25],
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def run_o4a_calibration(cfg: Dict[str, Any], cosmo: CosmologyTable, out_dir: Path) -> DetectorSNRModel:
    hdf_path = Path(cfg["o4a_hdf_path"])
    manifest_path = hdf_path.parent / "manifest.json"
    manifest = inspect_and_write_o4a_manifest(hdf_path, manifest_path)
    print(f"[O4a] Inspected {hdf_path.name}: {manifest['n_bbh_recorded']} BBH injections, "
          f"{manifest['n_detected_bbh_far_lt_1yr']} detected (FAR < 1/yr)", flush=True)

    snr_model, diag = fit_to_o4a_injections(
        hdf_path=hdf_path,
        cosmo_table=cosmo,
        far_threshold=float(cfg["far_threshold"]),
        z_max=3.0,
        n_pop_grid=48,
        seed=int(cfg["seed"]),
    )
    f_duty = float(diag["f_duty"])
    snr_model.save_yaml(
        cfg["calibrated_snr_yaml"],
        metadata={
            "source": "Zenodo 16740117 (GWTC-4.0 O4a sensitivity)",
            "far_threshold_yr_inv": float(cfg["far_threshold"]),
            "f_duty_wall_time": f_duty,
            "shape_max_rel_err": float(diag["shape_max_rel_err"]),
            "mean_abs_rel_err": float(diag["mean_abs_rel_err"]),
            "max_abs_rel_err": float(diag["max_abs_rel_err"]),
        },
    )
    print(f"[O4a] Calibrated SNR model: {snr_model.to_dict()}", flush=True)
    print(
        f"[O4a] PSD shape_max_rel_err={diag['shape_max_rel_err']:.2%}, "
        f"f_duty={f_duty:.3f}, P_det mean_rel_err={diag['mean_abs_rel_err']:.2%}, "
        f"max_rel_err={diag['max_abs_rel_err']:.2%}",
        flush=True,
    )

    # Plot calibration figure specifically on LVK injection horizon z_max=3.0, scaled by f_duty
    inj = load_o4a_injections(hdf_path, far_threshold=float(cfg["far_threshold"]))
    mm = PowerLawPeakMassModel()
    sel_int = PopulationSelectionIntegrator(
        cosmo, snr_model, z_max=3.0, n_mc_pool=60_000, seed=42
    )

    fid = dict(cfg["exp1"]["fiducial"])
    H0_scan = np.linspace(45.0, 115.0, 12)
    lvk_h0, mod_h0 = [], []
    for h0 in H0_scan:
        p = dict(fid, H0=float(h0))
        lvk_h0.append(compute_lvk_pdet_on_population(inj, cosmo, p, mass_model=mm, z_max=3.0))
        mod_h0.append(f_duty * sel_int.p_det_population(p))

    mu_scan = np.linspace(25.0, 45.0, 11)
    lvk_mu, mod_mu = [], []
    for mu in mu_scan:
        p = dict(fid, mu_m=float(mu))
        lvk_mu.append(compute_lvk_pdet_on_population(inj, cosmo, p, mass_model=mm, z_max=3.0))
        mod_mu.append(f_duty * sel_int.p_det_population(p))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    lvk_vals = np.array(diag["lvk_pdets"])
    mod_vals = np.array(diag["model_pdets"])
    ax = axes[0]
    ax.scatter(lvk_vals * 1e2, mod_vals * 1e2, s=28, alpha=0.85, color="#1f77b4", edgecolors="white", lw=0.5)
    lims = [0.0, max(lvk_vals.max(), mod_vals.max()) * 105.0]
    ax.plot(lims, lims, "k--", lw=1.2, label="1:1 Parity")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"LVK O4a Official $P_{\mathrm{det}}(\Lambda)$ [%]")
    ax.set_ylabel(rf"$f_{{\mathrm{{duty}}}}\cdot P_{{\mathrm{{det}}}}(\Lambda)$ ($f_{{\mathrm{{duty}}}}={f_duty:.2f}$) [%]")
    ax.set_title(f"48-Pop Bank (Mean Err: {diag['mean_abs_rel_err']:.2%}, Shape: {diag['shape_max_rel_err']:.2%})")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(H0_scan, np.array(lvk_h0) * 1e2, "o-", label="LVK O4a Injections", color="#d62728")
    ax.plot(H0_scan, np.array(mod_h0) * 1e2, "s--", label=rf"Calibrated $\times f_{{\mathrm{{duty}}}}$", color="#1f77b4")
    ax.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.set_ylabel(r"$P_{\mathrm{det}}(\Lambda)$ [%]")
    ax.set_title(r"Selection vs. $H_0$ ($\mu_m=35\,M_\odot$, $z\leq 3$)")
    ax.legend()

    ax = axes[2]
    ax.plot(mu_scan, np.array(lvk_mu) * 1e2, "o-", label="LVK O4a Injections", color="#d62728")
    ax.plot(mu_scan, np.array(mod_mu) * 1e2, "s--", label=rf"Calibrated $\times f_{{\mathrm{{duty}}}}$", color="#1f77b4")
    ax.set_xlabel(r"$\mu_m\ [M_\odot]$")
    ax.set_ylabel(r"$P_{\mathrm{det}}(\Lambda)$ [%]")
    ax.set_title(r"Selection vs. $\mu_m$ ($H_0=70$, $z\leq 3$)")
    ax.legend()

    fig.suptitle(f"O4a Search Sensitivity Calibration (Zenodo 16740117, FAR < 1/yr, f_duty={f_duty:.3f})", y=1.02, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_dir / "o4a_selection_calibration.png", bbox_inches="tight")
    plt.close(fig)
    return snr_model


def _eval_2d_hbi_on_h0_slice(
    x_obs: np.ndarray,
    H0_grid: np.ndarray,
    mu_fixed: float,
    base_params: Dict[str, float],
    cosmo: CosmologyTable,
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    z_max: float,
    rng_seed: int = 777,
) -> np.ndarray:
    """Vectorized 1D H0 profile posterior for z_max sensitivity verification."""
    rng = np.random.default_rng(rng_seed)
    mm = PowerLawPeakMassModel()
    zm = RedshiftRateModel(cosmo, z_max=z_max)
    sel_int = PopulationSelectionIntegrator(cosmo, snr_model, z_max=z_max, n_mc_pool=40_000, seed=99)

    n_ev = x_obs.shape[0]
    n_s = 1500
    props = [
        noise.sample_detector_importance_proposal(rng, x_obs[i], n_samples=n_s, snr_model=snr_model, n_theta_k=10, n_rho_k=12)
        for i in range(n_ev)
    ]
    mc_all = np.stack([pr[0] for pr in props], axis=0)  # (N, S)
    q_all = np.stack([pr[1] for pr in props], axis=0)
    dl_all = np.stack([pr[2] for pr in props], axis=0)
    kop_all = np.stack([pr[3] for pr in props], axis=0)

    log_post = np.zeros_like(H0_grid, dtype=np.float64)
    p = dict(base_params, mu_m=mu_fixed)
    for k_idx, h0 in enumerate(H0_grid):
        p["H0"] = float(h0)
        p_det = sel_int.p_det_2d_quadrature(p, n_z=64, n_m1=48, n_q=16)
        if p_det <= 0.0:
            log_post[k_idx] = -np.inf
            continue
        z_p = cosmo.z_from_dL_gw(dl_all, H0=p["H0"], omega_m=p["omega_m"], xi0=p["xi0"], z_upper=z_max)
        valid = np.isfinite(z_p) & (z_p >= 0.0) & (z_p <= z_max)
        contrib = np.zeros_like(mc_all)
        if np.any(valid):
            zv = z_p[valid]
            qv = q_all[valid]
            m1v = m1_from_chirp_mass(mc_all[valid] / (1.0 + zv), qv)
            pm = mm.pdf_m1_q(
                m1v,
                qv,
                alpha=p["alpha"],
                m_min=p["m_min"],
                m_max=p["m_max"],
                lambda_peak=p["lambda_peak"],
                mu_m=p["mu_m"],
                sigma_m=p["sigma_m"],
                delta_m=p["delta_m"],
                beta_q=p["beta_q"],
            )
            pz = zm.pdf(zv, omega_m=p["omega_m"], kappa=p["kappa"])
            jac = cosmo.jacobian_src_m1q_to_det_mc_q_dL(
                qv, zv, H0=p["H0"], omega_m=p["omega_m"], xi0=p["xi0"]
            )
            contrib[valid] = (pm * pz / jac) * kop_all[valid]
        ev_likes = np.mean(contrib, axis=1)
        if np.any(ev_likes <= 0.0):
            log_post[k_idx] = -np.inf
        else:
            log_post[k_idx] = float(np.sum(np.log(ev_likes))) - n_ev * np.log(p_det)
    lp = np.exp(log_post - np.max(log_post))
    lp /= np.trapezoid(lp, H0_grid)
    return lp


def _posterior_stats(grid: np.ndarray, pdf: np.ndarray) -> Tuple[float, float, float]:
    cdf = np.zeros_like(grid)
    cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
    cdf /= cdf[-1]
    q16, q50, q84 = np.interp([0.16, 0.50, 0.84], cdf, grid)
    mean = float(np.trapezoid(grid * pdf, grid))
    std = float(np.sqrt(np.trapezoid(((grid - mean) ** 2) * pdf, grid)))
    return float(q50), float(q84 - q16), std


def run_zmax_audit(
    cfg: Dict[str, Any],
    cosmo: CosmologyTable,
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    out_dir: Path,
) -> Dict[str, Any]:
    corners = {
        "Fiducial (H0=70, k=2.7, m_max=85)": {
            "H0": 70.0, "mu_m": 35.0, "alpha": 3.4, "kappa": 2.7,
            "lambda_peak": 0.04, "sigma_m": 3.5, "m_min": 5.0, "m_max": 85.0,
            "delta_m": 0.0, "beta_q": 1.1, "omega_m": 0.315, "xi0": 1.0,
        },
        "Stage C Corner (H0=120, k=5, m_max=110)": {
            "H0": 120.0, "mu_m": 45.0, "alpha": 1.5, "kappa": 5.0,
            "lambda_peak": 0.25, "sigma_m": 8.0, "m_min": 3.0, "m_max": 110.0,
            "delta_m": 0.0, "beta_q": 4.0, "omega_m": 0.315, "xi0": 1.0,
        },
        "Wide Prior Corner (H0=220, k=5, m_max=110)": {
            "H0": 220.0, "mu_m": 45.0, "alpha": 1.5, "kappa": 5.0,
            "lambda_peak": 0.25, "sigma_m": 8.0, "m_min": 3.0, "m_max": 110.0,
            "delta_m": 0.0, "beta_q": 4.0, "omega_m": 0.315, "xi0": 1.0,
        },
        "Exp 7 Mod-GW Corner (H0=120, Xi0=0.3, Om=0.15, k=5)": {
            "H0": 120.0, "mu_m": 45.0, "alpha": 1.5, "kappa": 5.0,
            "lambda_peak": 0.25, "sigma_m": 8.0, "m_min": 3.0, "m_max": 110.0,
            "delta_m": 0.0, "beta_q": 4.0, "omega_m": 0.15, "xi0": 0.3,
        },
    }

    z_candidates = [2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    z_ceil = float(cfg.get("z_max_ceiling", 10.0))
    tail_results: Dict[str, Dict[str, float]] = {}

    sel_base = PopulationSelectionIntegrator(cosmo, snr_model, z_max=z_ceil)
    for label, p in corners.items():
        tail_results[label] = {}
        for zc in z_candidates:
            frac = sel_base.tail_fraction_between(p, z_low=zc, z_high=z_ceil, n_samples=150_000, seed=404)
            tail_results[label][f"z_{zc:.1f}_to_{z_ceil:.1f}"] = float(frac)

    # Check posterior drift across z_max in [3.0, 4.0, 5.0, 6.0] on an N=150 catalog
    # at high-H0 / high-kappa (H0=105, kappa=4.0, m_max=95) simulated at z_max=6.0.
    rng = np.random.default_rng(123)
    test_params = {
        "H0": 105.0, "mu_m": 38.0, "alpha": 2.4, "kappa": 4.0,
        "lambda_peak": 0.10, "sigma_m": 4.0, "m_min": 5.0, "m_max": 95.0,
        "delta_m": 0.0, "beta_q": 1.1, "omega_m": 0.315, "xi0": 1.0,
    }
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=6.0)
    x_cat = sim.simulate_catalog(test_params, n_events=150, rng=rng)
    h0_grid = np.linspace(55.0, 145.0, 91)
    post_by_z = {}
    stats_by_z = {}
    for zm_val in [3.0, 4.0, 5.0, 6.0]:
        pdf = _eval_2d_hbi_on_h0_slice(
            x_cat, h0_grid, mu_fixed=38.0, base_params=test_params,
            cosmo=cosmo, snr_model=snr_model, noise=noise, z_max=zm_val, rng_seed=888
        )
        med, width, std = _posterior_stats(h0_grid, pdf)
        post_by_z[str(zm_val)] = pdf
        stats_by_z[str(zm_val)] = {"median": med, "width68": width, "std": std}

    ref_std = stats_by_z["6.0"]["std"]
    med_drift_30 = abs(stats_by_z["3.0"]["median"] - stats_by_z["4.0"]["median"]) / ref_std
    w_drift_30 = abs(stats_by_z["3.0"]["width68"] - stats_by_z["4.0"]["width68"]) / ref_std
    med_drift_40 = abs(stats_by_z["4.0"]["median"] - stats_by_z["6.0"]["median"]) / ref_std
    w_drift_40 = abs(stats_by_z["4.0"]["width68"] - stats_by_z["6.0"]["width68"]) / ref_std

    tail_gate_threshold = 0.005
    posterior_gate_threshold = 0.02
    stage_specific_tail_gates = {
        "baseline_stage_c": {
            "corner": "Stage C Corner (H0=120, k=5, m_max=110)",
            "z_max": float(cfg["z_max_baseline"]),
            "tail_fraction": float(tail_results["Stage C Corner (H0=120, k=5, m_max=110)"][f"z_{cfg['z_max_baseline']:.1f}_to_{z_ceil:.1f}"]),
        },
        "wide_prior": {
            "corner": "Wide Prior Corner (H0=220, k=5, m_max=110)",
            "z_max": float(cfg.get("z_max_wide", 6.0)),
            "tail_fraction": float(tail_results["Wide Prior Corner (H0=220, k=5, m_max=110)"][f"z_{cfg.get('z_max_wide', 6.0):.1f}_to_{z_ceil:.1f}"]),
        },
        "exp7": {
            "corner": "Exp 7 Mod-GW Corner (H0=120, Xi0=0.3, Om=0.15, k=5)",
            "z_max": float(cfg.get("z_max_exp7", 8.0)),
            "tail_fraction": float(tail_results["Exp 7 Mod-GW Corner (H0=120, Xi0=0.3, Om=0.15, k=5)"][f"z_{cfg.get('z_max_exp7', 8.0):.1f}_to_{z_ceil:.1f}"]),
        },
    }
    for gate in stage_specific_tail_gates.values():
        gate["threshold_fraction"] = tail_gate_threshold
        gate["pass"] = bool(gate["tail_fraction"] < tail_gate_threshold)

    stage_specific_posterior_gate = {
        "comparison": "z_max=4.0 versus z_max=6.0",
        "median_drift_in_sigma": float(med_drift_40),
        "width68_drift_in_sigma": float(w_drift_40),
        "threshold_in_sigma": posterior_gate_threshold,
        "pass": bool(max(med_drift_40, w_drift_40) < posterior_gate_threshold),
    }
    legacy_single_cut_drift = {
        "comparison": "z_max=3.0 versus z_max=4.0",
        "median_drift_in_sigma": float(med_drift_30),
        "width68_drift_in_sigma": float(w_drift_30),
        "threshold_in_sigma": posterior_gate_threshold,
        "pass": bool(max(med_drift_30, w_drift_30) < posterior_gate_threshold),
    }
    gate_assessment = {
        "policy": "stage_specific",
        "tail_threshold_fraction": tail_gate_threshold,
        "posterior_drift_threshold_sigma": posterior_gate_threshold,
        "tail_gates": stage_specific_tail_gates,
        "posterior_drift_gate": stage_specific_posterior_gate,
        "legacy_single_cut_drift": legacy_single_cut_drift,
        "all_stage_specific_gates_pass": bool(
            all(g["pass"] for g in stage_specific_tail_gates.values())
            and stage_specific_posterior_gate["pass"]
        ),
    }

    audit = {
        "z_max_baseline": float(cfg["z_max_baseline"]),
        "z_max_wide": float(cfg.get("z_max_wide", 6.0)),
        "z_max_exp7": float(cfg.get("z_max_exp7", 8.0)),
        "z_ceil": z_ceil,
        "tail_fractions": tail_results,
        "posterior_stats_H0_105_k4": stats_by_z,
        "median_drift_3.0_vs_4.0_in_sigma": float(med_drift_30),
        "width68_drift_3.0_vs_4.0_in_sigma": float(w_drift_30),
        "median_drift_4.0_vs_6.0_in_sigma": float(med_drift_40),
        "width68_drift_4.0_vs_6.0_in_sigma": float(w_drift_40),
        "gate_assessment": gate_assessment,
    }
    with open(out_dir / "zmax_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    ax = axes[0]
    colors = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c"]
    for (label, vals), col in zip(tail_results.items(), colors):
        ys = [max(vals[f"z_{zc:.1f}_to_{z_ceil:.1f}"] * 100.0, 1e-4) for zc in z_candidates]
        ax.plot(z_candidates, ys, "o-", label=label, color=col, lw=1.8)
    ax.axhline(0.5, color="k", ls="--", lw=1.2, label="0.5% Gate Threshold")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 100.0)
    ax.set_xlabel(r"Candidate $z_{\max}$ Cutoff")
    ax.set_ylabel(rf"Out-of-Bounds Tail ($z \in [z_{{\max}}, {z_ceil:.0f}]$) [%]")
    ax.set_title(r"Worst-Case Prior Corner $z_{\max}$ Tail Fraction")
    ax.legend(fontsize=7.8, loc="lower left")

    ax = axes[1]
    for zm_val, ls in [("3.0", ":"), ("4.0", "-"), ("5.0", "--"), ("6.0", "-.")]:
        ax.plot(h0_grid, post_by_z[zm_val], ls=ls, lw=1.8, label=rf"$z_{{\max}}={zm_val}$ (med={stats_by_z[zm_val]['median']:.2f})")
    ax.axvline(105.0, color="gray", ls=":", lw=1.0, label=r"True $H_0=105$")
    ax.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.set_ylabel("Posterior Density")
    ax.set_title(f"Posterior Drift (4.0 -> 6.0): dMed={med_drift_40:.2%} " + r"$\sigma$" + f", dW68={w_drift_40:.2%} " + r"$\sigma$")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "zmax_tail_stability.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[z_max Audit] Tail fractions: {json.dumps(tail_results)}", flush=True)
    print(f"[z_max Audit] 4.0->6.0 drift: median={med_drift_40:.3%} sigma, width68={w_drift_40:.3%} sigma", flush=True)
    return audit


def _kde_mode_1d(samples: np.ndarray, grid: np.ndarray) -> float:
    if samples.size < 25:
        return float(np.median(samples))
    kde = gaussian_kde(samples, bw_method="scott")
    vals = kde(grid)
    return float(grid[int(np.argmax(vals))])


def run_exp1(
    cfg: Dict[str, Any],
    cosmo: CosmologyTable,
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    out_dir: Path,
) -> None:
    z_max = float(cfg["z_max_baseline"])
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=z_max)
    fid = dict(cfg["exp1"]["fiducial"])
    rng = np.random.default_rng(int(cfg["seed"]) + 10)

    # 1. Mass shift & dL distribution for H0 in {50, 70, 90}
    n_dist = int(cfg["exp1"]["n_events_dist"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    h0_colors = {50.0: "#1f77b4", 70.0: "#2ca02c", 90.0: "#d62728"}
    m_bins = np.linspace(5.0, 120.0, 58)
    dl_bins = np.linspace(100.0, 5500.0, 55)

    for h0 in cfg["exp1"]["H0_values"]:
        p = dict(fid, H0=float(h0))
        _, lat = sim.simulate_catalog(p, n_events=n_dist, rng=rng, return_latent=True)
        col = h0_colors[float(h0)]
        axes[0].hist(lat["m1_det"], bins=m_bins, density=True, histtype="step", lw=2.0, color=col,
                     label=rf"$H_0={h0:.0f}$ (med $m_1^{{\mathrm{{det}}}}={np.median(lat['m1_det']):.1f}\,M_\odot$)")
        axes[1].hist(lat["dL_gw"], bins=dl_bins, density=True, histtype="step", lw=2.0, color=col,
                     label=rf"$H_0={h0:.0f}$ (med $d_L={np.median(lat['dL_gw']):.0f}$ Mpc)")

    axes[0].axvline(fid["mu_m"], color="k", ls="--", lw=1.2, label=rf"Source Peak $\mu_m={fid['mu_m']:.0f}\,M_\odot$")
    axes[0].set_xlabel(r"Detector-Frame Primary Mass $m_1^{\mathrm{det}}\ [M_\odot]$")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title(r"Redshift Stretch of BBH Mass Spectrum ($\mu_m=35\,M_\odot$)")
    axes[0].legend(fontsize=8.5)

    axes[1].set_xlabel(r"Luminosity Distance $d_L\ [\mathrm{Mpc}]$")
    axes[1].set_ylabel("Probability Density")
    axes[1].set_title(r"Detected Luminosity Distance Distribution")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_mass_shift.png", bbox_inches="tight")
    plt.close(fig)

    # 2. dL-binned three-line plot (Theory vs Noiseless Detected Mode vs Noisy Observed Mode)
    n_bin = int(cfg["exp1"]["n_events_binned"])
    # Use a stronger peak weight (0.25) for the mode-tracking visual clarity OR fiducial 0.04?
    # Let's check fiducial 0.04 first (which after Malmquist selection still has a clean ~35 Msun peak!)
    # Actually let's check both or plot fiducial lambda_peak=0.04 and annotate!
    p_fid = dict(fid, H0=70.0)
    x_obs, lat = sim.simulate_catalog(p_fid, n_events=n_bin, rng=rng, return_latent=True)
    m1_det_obs = m1_from_chirp_mass(np.exp(x_obs[:, 0]), x_obs[:, 1])
    dL_obs = np.exp(x_obs[:, 2])

    dl_edges = np.linspace(400.0, 3200.0, 11)
    dl_centers = 0.5 * (dl_edges[:-1] + dl_edges[1:])
    mode_grid = np.linspace(24.0, 95.0, 400)
    # Focus KDE around the Gaussian peak region [26 * (1+z_est), 55 * (1+z_est)] so low-mass PL doesn't dominate
    modes_clean, modes_noisy = [], []
    err_clean, err_noisy = [], []
    for b_lo, b_hi in zip(dl_edges[:-1], dl_edges[1:]):
        d_mid = 0.5 * (b_lo + b_hi)
        z_est = float(cosmo.z_from_dL_gw(d_mid, H0=70.0, omega_m=0.315))
        win_lo = 25.0 * (1.0 + z_est)
        win_hi = 52.0 * (1.0 + z_est)
        sub_grid = np.linspace(win_lo, win_hi, 300)

        m_clean_bin = lat["m1_det"][(lat["dL_gw"] >= b_lo) & (lat["dL_gw"] < b_hi)]
        m_c_w = m_clean_bin[(m_clean_bin >= win_lo) & (m_clean_bin <= win_hi)]
        modes_clean.append(_kde_mode_1d(m_c_w, sub_grid))
        err_clean.append(1.25 * np.std(m_c_w) / np.sqrt(max(len(m_c_w), 1)) if len(m_c_w) > 5 else 0.0)

        m_noisy_bin = m1_det_obs[(dL_obs >= b_lo) & (dL_obs < b_hi)]
        m_n_w = m_noisy_bin[(m_noisy_bin >= win_lo) & (m_noisy_bin <= win_hi)]
        modes_noisy.append(_kde_mode_1d(m_n_w, sub_grid))
        err_noisy.append(1.25 * np.std(m_n_w) / np.sqrt(max(len(m_n_w), 1)) if len(m_n_w) > 5 else 0.0)

    dl_smooth = np.linspace(0.0, 3400.0, 200)
    z_smooth = cosmo.z_from_dL_gw(dl_smooth, H0=70.0, omega_m=0.315)
    m_theory = fid["mu_m"] * (1.0 + z_smooth)
    m_taylor2 = (
        fid["mu_m"]
        + (fid["mu_m"] * 70.0 / C_KM_S) * dl_smooth
        + (fid["mu_m"] * (70.0 ** 2) * (3.0 * 0.315 - 4.0) / (4.0 * (C_KM_S ** 2))) * (dl_smooth ** 2)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ax = axes[0]
    ax.plot(dl_smooth, m_theory, "k-", lw=2.2, label=r"Theory: $\mu_m [1 + z(d_L)]$ ($H_0=70$)")
    ax.plot(dl_smooth, m_taylor2, "k:", lw=1.6, label="2nd-order Hubble Expansion")
    ax.errorbar(dl_centers, modes_clean, yerr=err_clean, fmt="o--", color="#1f77b4", capsize=3,
                label=r"Noiseless Detected KDE Mode ($m_1^{\mathrm{det}}$ vs $d_L^{\mathrm{true}}$)")
    ax.errorbar(dl_centers, modes_noisy, yerr=err_noisy, fmt="s-", color="#d62728", capsize=3,
                label=r"Noisy Observed KDE Mode ($m_{1,\mathrm{obs}}^{\mathrm{det}}$ vs $d_L^{\mathrm{obs}}$)")
    ax.set_xlabel(r"Luminosity Distance $d_L\ [\mathrm{Mpc}]$")
    ax.set_ylabel(r"Detector-Frame Peak Mass $m_{\mathrm{peak}}^{\mathrm{det}}\ [M_\odot]$")
    ax.set_title(r"Hubble-Diagram Intercept-Slope Decoupling ($\mu_m=35\,M_\odot$)")
    ax.legend(fontsize=8.2, loc="upper left")

    ax = axes[1]
    for h0, col in h0_colors.items():
        z_s = cosmo.z_from_dL_gw(dl_smooth, H0=float(h0), omega_m=0.315)
        ax.plot(dl_smooth, fid["mu_m"] * (1.0 + z_s), color=col, lw=2.0,
                label=rf"Theory $H_0={h0:.0f}$ (slope $\propto \mu_m H_0 / c$)")
        # Also sample noisy observed modes for H0=50 and 90 (reuse H0=70)
        if h0 == 70.0:
            ax.plot(dl_centers, modes_noisy, "s", color=col, ms=5)
        else:
            p_h = dict(fid, H0=float(h0))
            xo_h, _ = sim.simulate_catalog(p_h, n_events=30_000, rng=rng, return_latent=True)
            m1_h = m1_from_chirp_mass(np.exp(xo_h[:, 0]), xo_h[:, 1])
            dl_h = np.exp(xo_h[:, 2])
            m_n_list = []
            for b_lo, b_hi in zip(dl_edges[:-1], dl_edges[1:]):
                z_est = float(cosmo.z_from_dL_gw(0.5 * (b_lo + b_hi), H0=float(h0), omega_m=0.315))
                wl, wh = 25.0 * (1.0 + z_est), 52.0 * (1.0 + z_est)
                sub_g = np.linspace(wl, wh, 250)
                sub = m1_h[(dl_h >= b_lo) & (dl_h < b_hi)]
                sub = sub[(sub >= wl) & (sub <= wh)]
                m_n_list.append(_kde_mode_1d(sub, sub_g))
            ax.plot(dl_centers, m_n_list, "s", color=col, ms=5, alpha=0.85)
    ax.set_xlabel(r"Luminosity Distance $d_L\ [\mathrm{Mpc}]$")
    ax.set_ylabel(r"Detector-Frame Peak Mass $m_{\mathrm{peak}}^{\mathrm{det}}\ [M_\odot]$")
    ax.set_title(r"Slope Sensitivity to $H_0$ ($H_0 \in \{50, 70, 90\}$)")
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_dL_binned_peak.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Single-distance-slice (H0, mu_m) negative correlation degeneracy vs multi-slice breaking
    n_deg = int(cfg["exp1"]["n_events_degeneracy"])
    x_full, lat_full = sim.simulate_catalog(p_fid, n_events=800, rng=rng, return_latent=True)
    dL_full = np.exp(x_full[:, 2])
    slice_mid = x_full[(dL_full >= 1100.0) & (dL_full <= 1700.0)][:40]
    slice_near = x_full[(dL_full >= 450.0) & (dL_full <= 950.0)][:35]
    slice_far = x_full[(dL_full >= 1900.0) & (dL_full <= 2900.0)][:35]
    sub_full = x_full[:n_deg]

    H0_g = np.linspace(42.0, 118.0, 39)
    mu_g = np.linspace(26.0, 44.0, 37)
    mm = PowerLawPeakMassModel()
    zm = RedshiftRateModel(cosmo, z_max=z_max)
    sel_int = PopulationSelectionIntegrator(cosmo, snr_model, z_max=z_max, n_mc_pool=25_000, seed=55)

    def _eval_2d_grid(x_sub: np.ndarray, seed_p: int) -> np.ndarray:
        r_p = np.random.default_rng(seed_p)
        n_sub = x_sub.shape[0]
        n_s = 700
        props = [
            noise.sample_detector_importance_proposal(r_p, x_sub[i], n_samples=n_s, snr_model=snr_model, n_theta_k=8, n_rho_k=10)
            for i in range(n_sub)
        ]
        mc_all = np.stack([pr[0] for pr in props], axis=0)  # (N, S)
        q_all = np.stack([pr[1] for pr in props], axis=0)
        dl_all = np.stack([pr[2] for pr in props], axis=0)
        kop_all = np.stack([pr[3] for pr in props], axis=0)

        log_p = np.zeros((H0_g.size, mu_g.size), dtype=np.float64)
        for ih, h0 in enumerate(H0_g):
            # z_p, p_z, jac, m1v depend ONLY on H0 (not mu_m!) -> compute once per H0!
            zp = cosmo.z_from_dL_gw(dl_all, H0=float(h0), omega_m=0.315, z_upper=z_max)
            v = np.isfinite(zp) & (zp >= 0.0) & (zp <= z_max)
            zv = zp[v]
            qv = q_all[v]
            m1v = m1_from_chirp_mass(mc_all[v] / (1.0 + zv), qv)
            pz = zm.pdf(zv, omega_m=0.315, kappa=p_fid["kappa"])
            jac = cosmo.jacobian_src_m1q_to_det_mc_q_dL(qv, zv, H0=float(h0), omega_m=0.315)
            base_w = (pz / jac) * kop_all[v]
            for im, mu in enumerate(mu_g):
                p_cur = dict(p_fid, H0=float(h0), mu_m=float(mu))
                pd = sel_int.p_det_population(p_cur)
                if pd <= 0.0 or not np.any(v):
                    log_p[ih, im] = -np.inf
                    continue
                pm = mm.pdf_m1_q(
                    m1v, qv, alpha=p_cur["alpha"], m_min=p_cur["m_min"], m_max=p_cur["m_max"],
                    lambda_peak=p_cur["lambda_peak"], mu_m=float(mu), sigma_m=p_cur["sigma_m"],
                    delta_m=p_cur["delta_m"], beta_q=p_cur["beta_q"],
                )
                contrib = np.zeros_like(mc_all)
                contrib[v] = pm * base_w
                ev_likes = np.mean(contrib, axis=1)
                if np.any(ev_likes <= 0.0):
                    log_p[ih, im] = -np.inf
                else:
                    log_p[ih, im] = float(np.sum(np.log(ev_likes))) - n_sub * np.log(pd)
        post = np.exp(log_p - np.max(log_p))
        post /= np.sum(post)
        return post

    def _level_68(post: np.ndarray) -> float:
        s = np.sort(post.ravel())[::-1]
        c = np.cumsum(s)
        idx = int(np.searchsorted(c, 0.68))
        return float(s[min(idx, s.size - 1)])

    post_mid = _eval_2d_grid(slice_mid, 101)
    post_near = _eval_2d_grid(slice_near, 102)
    post_far = _eval_2d_grid(slice_far, 103)
    post_full = _eval_2d_grid(sub_full, 104)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    MU, HH = np.meshgrid(mu_g, H0_g)

    ax = axes[0]
    ax.contourf(MU, HH, post_mid, levels=15, cmap="Blues", alpha=0.75)
    ax.contour(MU, HH, post_mid, levels=[_level_68(post_mid)], colors="#08519c", linewidths=2.0)
    # Analytical iso-redshift degeneracy curve at dL = 1400 Mpc, m_peak^det = 35*(1+z(1400, 70))
    z_mid_true = float(cosmo.z_from_dL_gw(1400.0, H0=70.0, omega_m=0.315))
    m_det_ref = 35.0 * (1.0 + z_mid_true)
    mu_curve = np.linspace(26.0, 44.0, 100)
    z_req = m_det_ref / mu_curve - 1.0
    h0_curve = np.where(z_req > 0.0, (C_KM_S / 1400.0) * (1.0 + z_req) * cosmo.d_C_tilde(np.maximum(z_req, 1e-6), 0.315), np.nan)
    ax.plot(mu_curve, h0_curve, "r--", lw=1.8, label=r"Analytical Degeneracy Curve ($\partial H_0/\partial\mu_m < 0$)")
    ax.scatter([35.0], [70.0], marker="*", s=160, color="gold", edgecolors="black", zorder=5, label="Truth (35, 70)")
    ax.set_xlim(26.0, 44.0)
    ax.set_ylim(42.0, 118.0)
    ax.set_xlabel(r"Source-Frame Peak Mass $\mu_m\ [M_\odot]$")
    ax.set_ylabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.set_title(r"Single Distance Slice ($d_L^{\mathrm{obs}} \in [1.1, 1.7]\,\mathrm{Gpc}$)")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.contour(MU, HH, post_near, levels=[_level_68(post_near)], colors="#1f77b4", linewidths=2.0, linestyles="--")
    ax.contour(MU, HH, post_far, levels=[_level_68(post_far)], colors="#ff7f0e", linewidths=2.0, linestyles="-.")
    ax.contourf(MU, HH, post_full, levels=15, cmap="Greens", alpha=0.65)
    ax.contour(MU, HH, post_full, levels=[_level_68(post_full)], colors="#006d2c", linewidths=2.2)
    ax.plot([], [], color="#1f77b4", ls="--", lw=2.0, label="Near Slice (0.45–0.95 Gpc)")
    ax.plot([], [], color="#ff7f0e", ls="-.", lw=2.0, label="Far Slice (1.9–2.9 Gpc)")
    ax.plot([], [], color="#006d2c", ls="-", lw=2.2, label=rf"Full Catalog ($N={n_deg}$)")
    ax.scatter([35.0], [70.0], marker="*", s=160, color="gold", edgecolors="black", zorder=5, label="Truth (35, 70)")
    ax.set_xlim(26.0, 44.0)
    ax.set_ylim(42.0, 118.0)
    ax.set_xlabel(r"Source-Frame Peak Mass $\mu_m\ [M_\odot]$")
    ax.set_ylabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.set_title("Multi-Distance Degeneracy Breaking (68% Credible Regions)")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_degeneracy_contours.png", bbox_inches="tight")
    plt.close(fig)
    print("[Exp 1] Saved all 3 figures cleanly.")


class _ProtoDeepSetsNPE(nn.Module):
    """~200k-parameter DeepSets + 5-layer Zuko NSF prototype for M4 benchmark."""

    def __init__(self, in_dim: int = 4, cond_dim: int = 128, context_dim: int = 2) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, cond_dim),
        )
        self.flow = zuko.flows.NSF(
            features=context_dim,
            context=cond_dim,
            transforms=5,
            hidden_features=(128, 128),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.phi(x)
        mean_h = h.mean(dim=1)
        std_h = h.std(dim=1, unbiased=False)
        return self.rho(torch.cat([mean_h, std_h], dim=-1))

    def loss(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        s = self.encode(x)
        return -self.flow(s).log_prob(theta).mean()


def run_m4_benchmark(
    cfg: Dict[str, Any],
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    out_dir: Path,
) -> Dict[str, Any]:
    bcfg = cfg["benchmark"]
    n_cat = int(bcfg["n_catalogs"])
    n_ev = int(bcfg["n_events"])
    z_max = float(cfg["z_max_baseline"])
    prior = STAGE_PRIORS["stage_a"]
    bench_h5 = out_dir / "_tmp_bench_1000.h5"

    # 1. Single-process simulation timing (100 catalogs extrapolated to 1000)
    t0 = time.perf_counter()
    simulate_dataset_hdf5(
        bench_h5, prior, n_catalogs=100, n_events=n_ev, snr_model=snr_model,
        noise_kernel=noise, z_max=z_max, seed=11, n_workers=1, chunk_size=100
    )
    t_100_1w = time.perf_counter() - t0

    # 2. Multi-process simulation timing (1,000 catalogs)
    t0 = time.perf_counter()
    simulate_dataset_hdf5(
        bench_h5, prior, n_catalogs=n_cat, n_events=n_ev, snr_model=snr_model,
        noise_kernel=noise, z_max=z_max, seed=22, n_workers=int(bcfg["n_workers_cpu"]), chunk_size=125
    )
    t_1000_mw = time.perf_counter() - t0
    h5_size_mb = bench_h5.stat().st_size / (1024 ** 2)

    with h5py.File(bench_h5, "r") as f:
        th_np = f["theta"][:]
        x_np = f["x"][:]
    bench_h5.unlink(missing_ok=True)

    # Normalize theta to [-1, 1]
    low = prior.low.astype(np.float32)
    high = prior.high.astype(np.float32)
    th_norm = 2.0 * (th_np - low) / (high - low) - 1.0
    # Standardize x
    x_mean = x_np.mean(axis=(0, 1), keepdims=True)
    x_std = x_np.std(axis=(0, 1), keepdims=True) + 1e-6
    x_norm = (x_np - x_mean) / x_std

    th_t = torch.from_numpy(th_norm)
    x_t = torch.from_numpy(x_norm)

    def _bench_device(dev_str: str, state_dict=None) -> Dict[str, Any]:
        torch.manual_seed(42)
        dev = torch.device(dev_str)
        model = _ProtoDeepSetsNPE().to(dev)
        if state_dict is not None:
            model.load_state_dict(state_dict)
        init_state_copy = (
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if state_dict is None
            else None
        )
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        bs = int(bcfg["batch_size"])
        n_epochs = int(bcfg["n_epochs"])

        # Numerical parity check on first batch before training
        with torch.no_grad():
            s0 = model.encode(x_t[:64].to(dev))
            lp0 = model.flow(s0).log_prob(th_t[:64].to(dev)).cpu().numpy()

        # Warmup 1 batch
        xb = x_t[:bs].to(dev)
        tb = th_t[:bs].to(dev)
        opt.zero_grad()
        loss = model.loss(tb, xb)
        loss.backward()
        opt.step()
        if dev_str == "mps":
            torch.mps.synchronize()

        t_start = time.perf_counter()
        losses = []
        for _ in range(n_epochs):
            perm = torch.randperm(n_cat)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_cat, bs):
                idx = perm[start : start + bs]
                xb = x_t[idx].to(dev)
                tb = th_t[idx].to(dev)
                opt.zero_grad()
                l = model.loss(tb, xb)
                l.backward()
                opt.step()
                ep_loss += float(l.item())
                n_batches += 1
            if dev_str == "mps":
                torch.mps.synchronize()
            losses.append(ep_loss / max(n_batches, 1))
        elapsed = time.perf_counter() - t_start
        return {
            "device": dev_str,
            "n_params": int(n_params),
            "total_5ep_sec": float(elapsed),
            "sec_per_epoch": float(elapsed / n_epochs),
            "epoch_losses": losses,
            "nan_detected": bool(not np.all(np.isfinite(losses))),
            "init_log_prob": lp0,
            "init_state": init_state_copy,
        }

    cpu_res = _bench_device("cpu")
    res: Dict[str, Any] = {
        "sim_1000_single_worker_est_sec": float(t_100_1w * 10.0),
        "sim_1000_multi_worker_sec": float(t_1000_mw),
        "sim_per_catalog_ms": float(t_1000_mw / n_cat * 1000.0),
        "extrap_1e5_sim_min": float((t_1000_mw * 100.0) / 60.0),
        "h5_1000_mb": float(h5_size_mb),
        "extrap_1e5_h5_gb": float(h5_size_mb * 100.0 / 1024.0),
        "n_params": cpu_res["n_params"],
        "cpu_5ep_sec": cpu_res["total_5ep_sec"],
        "cpu_sec_per_epoch": cpu_res["sec_per_epoch"],
        "cpu_extrap_1e5_100ep_min": float(cpu_res["sec_per_epoch"] * 100.0 * 100.0 / 60.0),
        "cpu_losses": cpu_res["epoch_losses"],
        "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)),
    }

    if torch.backends.mps.is_available():
        mps_res = _bench_device("mps", state_dict=cpu_res["init_state"])
        max_lp_diff = float(np.max(np.abs(cpu_res["init_log_prob"] - mps_res["init_log_prob"])))
        res.update({
            "mps_available": True,
            "mps_5ep_sec": mps_res["total_5ep_sec"],
            "mps_sec_per_epoch": mps_res["sec_per_epoch"],
            "mps_extrap_1e5_100ep_min": float(mps_res["sec_per_epoch"] * 100.0 * 100.0 / 60.0),
            "mps_speedup_vs_cpu": float(cpu_res["sec_per_epoch"] / max(mps_res["sec_per_epoch"], 1e-9)),
            "mps_max_log_prob_diff": max_lp_diff,
            "mps_losses": mps_res["epoch_losses"],
            "mps_nan_detected": mps_res["nan_detected"],
        })
    else:
        res["mps_available"] = False

    with open(out_dir / "m4_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[Benchmark] Summary: {json.dumps(res, indent=2)}")
    return res


def main() -> None:
    with open("configs/phase1.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    noise = ObservationNoiseKernel()

    snr_model = run_o4a_calibration(cfg, cosmo, out_dir)
    run_zmax_audit(cfg, cosmo, snr_model, noise, out_dir)
    run_exp1(cfg, cosmo, snr_model, noise, out_dir)
    run_m4_benchmark(cfg, snr_model, noise, out_dir)


if __name__ == "__main__":
    main()
