"""Shared utilities and plotting helpers for Phase 3 Exp 2 and Exp 3 scripts."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import corner
import h5py
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multiprocessing
import numpy as np
import pickle
import torch
import yaml
from concurrent.futures import ProcessPoolExecutor

from spectral_siren_npe.baselines import SummaryFlowNPE, SummaryFlowNPEEnsemble, run_xgboost_isolated
from spectral_siren_npe.calibration import (
    binomial_ci_clopper_pearson,
    compare_npe_vs_mcmc_hbi,
    holm_rank_rejections,
    marginal_h0_kl_info_gain,
    run_sbc_and_coverage,
)
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.features import FeatureStandardizer, extract_catalog_features
from spectral_siren_npe.hbi_mcmc import MCMCHBI
from spectral_siren_npe.models import (
    DeepSetsNPE,
    DeepSetsNPEEnsemble,
    SetTransformerNPE,
    SetTransformerNPEEnsemble,
)
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS, PriorSpec
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.simulator import simulate_dataset_hdf5
from spectral_siren_npe.train import NPETrainConfig, train_npe_model

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.4,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


PARAM_TEX: Dict[str, str] = {
    "H0": r"$H_0$",
    "mu_m": r"$\mu_m$",
    "alpha": r"$\alpha$",
    "kappa": r"$\kappa$",
    "lambda_peak": r"$\lambda_{\mathrm{peak}}$",
    "sigma_m": r"$\sigma_m$",
    "m_min": r"$m_{\min}$",
    "m_max": r"$m_{\max}$",
    "delta_m": r"$\delta_m$",
    "beta_q": r"$\beta_q$",
}


def load_or_generate_split(
    h5_path: Path,
    prior: PriorSpec,
    n_catalogs: int,
    n_events: int,
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    z_max: float,
    seed: int,
    n_workers: int,
    chunk_size: int,
    *,
    evolution_mode: str = "none",
    coevolve_cutoffs: str = "none",
) -> Tuple[np.ndarray, np.ndarray]:
    if h5_path.exists():
        with h5py.File(h5_path, "r") as f:
            if (
                int(f.attrs.get("n_catalogs", -1)) == int(n_catalogs)
                and int(f.attrs.get("n_events", -1)) == int(n_events)
                and int(f.attrs.get("seed", -1)) == int(seed)
                and float(f.attrs.get("z_max", "nan")) == z_max
                and f.attrs.get("prior_name") == prior.name
                and f.attrs.get("evolution_mode", "none") == evolution_mode
                and f.attrs.get("coevolve_cutoffs", "none") == coevolve_cutoffs
            ):
                print(f"[Data] Reusing existing {h5_path.name} ({n_catalogs} x {n_events})", flush=True)
                return f["theta"][:], f["x"][:]

    t0 = time.perf_counter()
    print(f"[Data] Generating {h5_path.name}: {n_catalogs} catalogs x {n_events} events...", flush=True)
    simulate_dataset_hdf5(
        h5_path,
        prior,
        n_catalogs=n_catalogs,
        n_events=n_events,
        snr_model=snr_model,
        noise_kernel=noise,
        z_max=z_max,
        evolution_mode=evolution_mode,
        coevolve_cutoffs=coevolve_cutoffs,
        seed=seed,
        n_workers=n_workers,
        chunk_size=chunk_size,
    )
    dt = time.perf_counter() - t0
    print(f"[Data] Generated {h5_path.name} in {dt:.1f}s ({h5_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    with h5py.File(h5_path, "r") as f:
        return f["theta"][:], f["x"][:]


def select_benchmark_indices_box(
    test_theta: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    n_interior: int,
    n_boundary: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Select well-interior catalogs + near-boundary catalogs across arbitrary D."""
    u = (test_theta - low[None, :]) / (high - low)[None, :]  # in [0, 1]^D
    min_edge_dist = np.min(np.minimum(u, 1.0 - u), axis=1)
    # Interior: all coords strictly inside [0.15, 0.85] (or top-most interior if high-D)
    int_candidates = np.flatnonzero(min_edge_dist >= 0.12)
    if int_candidates.size < n_interior:
        order = np.argsort(min_edge_dist)[::-1]
        int_idx = order[:n_interior].tolist()
        edge_pool = [int(i) for i in np.argsort(min_edge_dist) if i not in set(int_idx)]
        edge_idx = edge_pool[:n_boundary]
    else:
        int_idx = int_candidates[:n_interior].tolist()
        edge_candidates = np.flatnonzero(min_edge_dist < 0.08)
        edge_pool = [int(i) for i in edge_candidates if i not in set(int_idx)]
        if len(edge_pool) < n_boundary:
            edge_pool = [int(i) for i in np.argsort(min_edge_dist) if i not in set(int_idx)]
        edge_idx = edge_pool[:n_boundary]
    return int_idx + edge_idx, int_idx, edge_idx


def wrap_npe_callables(model):
    """Build CPU-eval (sample_fn, log_prob_fn) compatible with run_sbc_and_coverage."""
    model_cpu = model.cpu()
    model_cpu.eval()

    def _sample_fn(inp_np: np.ndarray, n_samp: int) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            s, zb = model_cpu.sample_posterior(
                torch.as_tensor(inp_np, dtype=torch.float32), n_samples=n_samp
            )
            return s.cpu().numpy(), zb.cpu().numpy()

    def _lp_fn(th_np: np.ndarray, inp_np: np.ndarray, zb_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            lp = model_cpu.log_prob(
                torch.as_tensor(th_np, dtype=torch.float32),
                torch.as_tensor(inp_np, dtype=torch.float32),
                z_box=torch.as_tensor(zb_np, dtype=torch.float32),
            )
            return lp.cpu().numpy()

    return _sample_fn, _lp_fn


def compute_posterior_median_rmse(
    model, inputs_np: np.ndarray, true_theta: np.ndarray, param_names: Sequence[str], batch_size: int = 128
) -> Dict[str, Dict[str, float]]:
    model_cpu = model.cpu()
    model_cpu.eval()
    preds = []
    with torch.no_grad():
        for st in range(0, len(inputs_np), batch_size):
            s, _ = model_cpu.sample_posterior(
                torch.as_tensor(inputs_np[st : st + batch_size], dtype=torch.float32),
                n_samples=1000,
            )
            preds.append(np.median(s.cpu().numpy(), axis=1))
    pred = np.concatenate(preds, axis=0)
    out: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(param_names):
        err = pred[:, j] - true_theta[:, j]
        out[str(name)] = {
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)),
        }
    return out


def benchmark_5k_latency_ms(model, single_inp: np.ndarray, n_repeats: int = 10) -> float:
    model_cpu = model.cpu()
    model_cpu.eval()
    x1 = torch.as_tensor(single_inp[None, ...], dtype=torch.float32)
    with torch.no_grad():
        _ = model_cpu.sample_posterior(x1, n_samples=5000)
        times = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            _ = model_cpu.sample_posterior(x1, n_samples=5000)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def strip_ranks(sbc_dict: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in sbc_dict.items() if k != "ranks"}


def plot_coverage_grid(
    model_sbc_map: Sequence[Tuple[str, Dict[str, Any], str, str]],
    param_names: Sequence[str],
    stage_title: str,
    out_path: Path,
) -> None:
    """Plot marginal + multivariate TARP empirical coverage curves against 95% Clopper-Pearson CIs."""
    m_cat = model_sbc_map[0][1]["m_catalogs"]
    nom_grid = np.linspace(0.05, 0.98, 60)
    ci_lo = [binomial_ci_clopper_pearson(int(round(p * m_cat)), m_cat)[0] * 100.0 for p in nom_grid]
    ci_hi = [binomial_ci_clopper_pearson(int(round(p * m_cat)), m_cat)[1] * 100.0 for p in nom_grid]

    panels: List[Tuple[str, str, bool]] = [
        (p, f"{PARAM_TEX.get(p, p)} Marginal", False) for p in param_names
    ] + [("tarp", f"{len(param_names)}D Joint TARP", True)]

    n_panels = len(panels)
    n_cols = min(4, n_panels) if n_panels > 5 else n_panels
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.4 * n_rows), squeeze=False)

    for idx, (key, title, is_tarp) in enumerate(panels):
        ax = axes[idx // n_cols, idx % n_cols]
        ax.fill_between(
            nom_grid * 100.0, ci_lo, ci_hi, color="gray", alpha=0.22,
            label="95% Clopper-Pearson Band" if idx == 0 else None,
        )
        ax.plot([0, 100], [0, 100], "k--", lw=1.1, label="Ideal" if idx == 0 else None)

        for m_label, sbc_d, col, mk in model_sbc_map:
            curve = sbc_d["tarp"]["curve"] if is_tarp else sbc_d["marginal_coverage"][key]["curve"]
            xs = [c["nominal"] * 100.0 for c in curve]
            ys = [c["empirical"] * 100.0 for c in curve]
            ax.plot(xs, ys, f"{mk}-", color=col, lw=1.6, ms=3.8, label=m_label if idx == 0 else None)

        for gx in (50, 68, 90):
            ax.axvline(gx, color="silver", ls=":", lw=0.8)
        ax.set_xlim(5, 98)
        ax.set_ylim(5, 98)
        ax.set_title(title, fontsize=10.2)
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel("Nominal Level [%]")
        if idx % n_cols == 0:
            ax.set_ylabel("Empirical Coverage [%]")

    for k in range(n_panels, n_rows * n_cols):
        axes[k // n_cols, k % n_cols].axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), bbox_to_anchor=(0.5, 1.02), frameon=True)
    fig.suptitle(f"{stage_title} (M={m_cat} Independent Holdout Catalogs, N=150)", y=1.06 if n_rows > 1 else 1.12, fontsize=12.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_corner_overlay(
    samples_list: Sequence[Tuple[str, np.ndarray, str]],
    truth: np.ndarray,
    param_indices: Sequence[int],
    param_names: Sequence[str],
    title: str,
    out_path: Path,
) -> None:
    """Create clean multi-model corner plot overlay + truth marker."""
    sub_idx = list(param_indices)
    labels = [PARAM_TEX.get(param_names[j], param_names[j]) for j in sub_idx]
    truth_sub = np.asarray([truth[j] for j in sub_idx], dtype=np.float64)

    fig = None
    handles = []
    for label, samp, col in samples_list:
        arr = np.asarray(samp, dtype=np.float64)[:, sub_idx]
        fig = corner.corner(
            arr,
            fig=fig,
            labels=labels,
            truths=truth_sub,
            truth_color="crimson",
            color=col,
            bins=28,
            smooth=1.0,
            levels=(0.68, 0.95),
            plot_datapoints=False,
            plot_density=False,
            fill_contours=False,
            hist_kwargs={"density": True, "linewidth": 1.6, "alpha": 0.9},
            contour_kwargs={"linewidths": 1.4, "alpha": 0.9},
        )
        handles.append(plt.Line2D([], [], color=col, lw=2.0, label=label))

    handles.append(plt.Line2D([], [], color="crimson", lw=1.6, marker="*", markersize=9, label="Truth"))
    if fig is not None:
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.96), frameon=True, fontsize=9.5)
        fig.suptitle(title, y=1.01, fontsize=12.0)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)


_MCMC_WORKER_CTX: Dict[str, Any] = {}


def _init_mcmc_worker(
    snr_params: Dict[str, float],
    prior: PriorSpec,
    z_max: float,
    n_is_samples: int,
    n_walkers: int,
    n_burn: int,
    n_steps: int,
) -> None:
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr = DetectorSNRModel(**snr_params)
    noise = ObservationNoiseKernel()
    _MCMC_WORKER_CTX["engine"] = MCMCHBI(
        cosmo, snr, noise, prior=prior, z_max=z_max, n_is_samples=n_is_samples
    )
    _MCMC_WORKER_CTX["n_walkers"] = n_walkers
    _MCMC_WORKER_CTX["n_burn"] = n_burn
    _MCMC_WORKER_CTX["n_steps"] = n_steps


def _eval_mcmc_worker(task: Tuple[int, np.ndarray, int, int]) -> Dict[str, Any]:
    k, x_cat, is_seed, mcmc_seed = task
    eng: MCMCHBI = _MCMC_WORKER_CTX["engine"]
    res = eng.sample_posterior(
        x_cat,
        n_walkers=_MCMC_WORKER_CTX["n_walkers"],
        n_burn=_MCMC_WORKER_CTX["n_burn"],
        n_steps=_MCMC_WORKER_CTX["n_steps"],
        is_seed=is_seed,
        mcmc_seed=mcmc_seed,
    )
    print(
        f"[MCMC Worker] task #{k} (is_seed={is_seed}) done in {res['elapsed_sec']:.1f}s "
        f"(ESS_min={res['mcmc_ess_min']:.0f}, max_rhat={max(res['split_rhat'].values()):.3f})",
        flush=True,
    )
    return res


def plot_highd_hbi_agreement_and_summary(
    stage_label: str,
    param_names: Sequence[str],
    hbi_results: Sequence[Mapping[str, Any]],
    repeat_audit: Mapping[str, Any],
    hbi_single_sec: float,
    cmp_map: Sequence[Tuple[str, Dict[str, Any], str, str]],
    sbc_map: Sequence[Tuple[str, Dict[str, Any], float]],
    xgb_metrics: Mapping[str, Any],
    out_path: Path,
) -> None:
    """Plot 4-panel high-D HBI agreement, per-parameter W1 breakdown, and summary table."""
    fig, axes = plt.subplots(
        2, 2, figsize=(14.4, 9.6), gridspec_kw={"width_ratios": [1.0, 1.28]}
    )

    # Panel 1: H0 median vs MCMCHBI
    ax = axes[0, 0]
    hbi_h0_med = [r["summary"]["H0"]["median"] for r in hbi_results]
    ax.plot([40, 120], [40, 120], "k--", lw=1.1)
    for label, cmp_d, col, mk in cmp_map:
        npe_med = [c["H0"]["npe_med"] for c in cmp_d["per_catalog"]]
        ax.scatter(
            hbi_h0_med, npe_med, s=42, alpha=0.86, marker=mk, color=col,
            label=f"{label} (W1={cmp_d['mean_w1_sigma']['H0']:.2f}" + r"$\sigma$)",
        )
    ax.set_xlabel(r"Model 0 (MCMC HBI) $H_0$ Median")
    ax.set_ylabel(r"NPE $H_0$ Median")
    ax.set_title(rf"{stage_label}: $H_0$ Median Agreement ({len(hbi_results)} Catalogs)")
    ax.legend(fontsize=8.2)

    # Panel 2: H0 68% CI width vs MCMCHBI
    ax = axes[0, 1]
    hbi_h0_w = [r["summary"]["H0"]["width68"] for r in hbi_results]
    lim_w = max(hbi_h0_w) * 1.15
    for label, cmp_d, col, mk in cmp_map:
        npe_w = [c["H0"]["npe_w68"] for c in cmp_d["per_catalog"]]
        lim_w = max(lim_w, max(npe_w) * 1.15)
        ax.scatter(
            hbi_h0_w, npe_w, s=42, alpha=0.86, marker=mk, color=col,
            label=f"{label} (ratio={cmp_d['mean_w68_ratio']['H0']:.3f})",
        )
    ax.plot([0, lim_w], [0, lim_w], "k--", lw=1.1)
    ax.set_xlim(0, lim_w)
    ax.set_ylim(0, lim_w)
    ax.set_xlabel(r"Model 0 (MCMC HBI) $H_0$ 68% Width")
    ax.set_ylabel(r"NPE $H_0$ 68% Width")
    ax.set_title(rf"{stage_label}: $H_0$ 68% Credible Width Agreement")
    ax.legend(fontsize=8.2)

    # Panel 3: Per-parameter W1 / sigma_HBI across all free parameters
    ax = axes[1, 0]
    n_p = len(param_names)
    xp = np.arange(n_p)
    bar_w = 0.25
    offsets = [-bar_w, 0.0, bar_w] if len(cmp_map) == 3 else np.linspace(-bar_w, bar_w, len(cmp_map))
    for (label, cmp_d, col, _), off in zip(cmp_map, offsets):
        vals = [cmp_d["mean_w1_sigma"][p] for p in param_names]
        ax.bar(xp + off, vals, width=bar_w * 0.92, color=col, alpha=0.86, label=label)
    ax.axhline(0.25, color="gray", ls=":", lw=0.9)
    ax.set_xticks(xp)
    ax.set_xticklabels([PARAM_TEX.get(p, p) for p in param_names], rotation=20 if n_p > 5 else 0)
    ax.set_ylabel(r"Mean Marginal $W_1 / \sigma_{\mathrm{HBI}}$")
    ax.set_title(f"{stage_label}: Per-Parameter Fidelity vs. MCMC HBI")
    ax.legend(fontsize=8.0)

    # Panel 4: Quantitative Summary Table + MCMC Diagnostics
    ax = axes[1, 1]
    ax.axis("off")
    med_sig_lnl = float(np.median([r["farr_diagnostics"]["median_sigma_lnL"] for r in hbi_results]))
    min_ess = float(np.min([r["mcmc_ess_min"] for r in hbi_results]))
    max_rhat = float(np.max([max(r["split_rhat"].values()) for r in hbi_results]))
    rep_h0 = float(repeat_audit["mean_median_shift_sigma"]["H0"])

    # sbc_map tuples: (short_name, sbc_dict, ms_5k)
    cols_hdr = ["Metric", "M0\n(MCMC HBI)", "M1a\n(XGB)"] + [s[0] for s in sbc_map]
    rows = [
        cols_hdr,
        ["SBC/Cov Pass", f"sig_lnL={med_sig_lnl:.2f}", "Point"] + [
            f"{s[1]['coverage_pass_count']}/{s[1]['coverage_total_checks']}" for s in sbc_map
        ],
        ["H0 & TARP Pass", f"ESS>={min_ess:.0f}", "—"] + [
            "PASS" if s[1]["h0_and_tarp_gates_pass"] else "FAIL" for s in sbc_map
        ],
        ["H0 68% Width", f"Rhat<={max_rhat:.2f}", "—"] + [
            f"{s[1]['marginal_coverage']['H0']['width68_median']:.2f}" for s in sbc_map
        ],
        ["Joint ELPD [nats]", f"MC={rep_h0:.2f}sig", "—"] + [
            f"{s[1]['elpd_mean']:.2f}" for s in sbc_map
        ],
        ["Marg H0 KL [nats]", "—", "—"] + [
            f"{s[1]['marginal_h0_kl_mean_nats']:.3f}" for s in sbc_map
        ],
        ["H0 Point RMSE", "—", f"{xgb_metrics['H0']['rmse']:.2f}"] + [
            f"{s[1]['point_rmse']['H0']['rmse']:.2f}" for s in sbc_map
        ],
        ["vs HBI W1(H0) [sig]", "0", "—"] + [
            f"{cmp_map[k][1]['mean_w1_sigma']['H0']:.3f}" for k in range(len(sbc_map))
        ],
        ["vs HBI W1(all) [sig]", "0", "—"] + [
            f"{np.mean(list(cmp_map[k][1]['mean_w1_sigma'].values())):.3f}" for k in range(len(sbc_map))
        ],
        ["Infer Time (5k)", f"{hbi_single_sec:.0f} s", "<1 ms"] + [
            f"{s[2]:.1f} ms" for s in sbc_map
        ],
    ]
    tbl = ax.table(
        cellText=rows[1:],
        colLabels=rows[0],
        colWidths=[0.26, 0.17, 0.11] + [0.46 / len(sbc_map)] * len(sbc_map),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.4)
    tbl.scale(1.0, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#eaeaf2")
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * 1.38)
        if c == 0:
            cell.get_text().set_ha("left")
            cell.PAD = 0.04
    ax.set_title(f"{stage_label} Quantitative Summary & MCMC Diagnostics", pad=10)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_highd_stage_experiment(
    stage_name: str,
    stage_label: str,
    cfg: Mapping[str, Any],
    corner_param_names: Sequence[str],
    reuse_checkpoints: bool = True,
) -> Dict[str, Any]:
    """Unified Stage B / Stage C Exp 2 pipeline (XGBoost, MCMC HBI, M1b, M2a, M2b)."""
    p_cfg = cfg["paths"]
    out_dir = Path(p_cfg["output_dir"])
    ds_dir = Path(p_cfg["dataset_dir"])
    ckpt_dir = Path(p_cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    scfg = cfg[stage_name]
    dcfg = scfg["datasets"]
    hcfg = scfg["mcmc_hbi"]
    mcfg = scfg["model"]
    tcfg = scfg["training"]

    prior = STAGE_PRIORS[stage_name]
    z_max = float(cfg["z_max"])
    n_events = int(cfg["n_events"])
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel.from_yaml(cfg["calibrated_snr_yaml"])
    noise = ObservationNoiseKernel()

    # 1. Datasets
    train_theta, train_x = load_or_generate_split(
        ds_dir / f"{stage_name}_n{n_events}_train.h5", prior, int(dcfg["n_train"]), n_events,
        snr_model, noise, z_max, int(dcfg["seed_train"]), int(dcfg["n_workers"]), int(dcfg["chunk_size"]),
    )
    val_theta, val_x = load_or_generate_split(
        ds_dir / f"{stage_name}_n{n_events}_val.h5", prior, int(dcfg["n_val"]), n_events,
        snr_model, noise, z_max, int(dcfg["seed_val"]), int(dcfg["n_workers"]), int(dcfg["chunk_size"]),
    )
    test_theta, test_x = load_or_generate_split(
        ds_dir / f"{stage_name}_n{n_events}_test_sbc.h5", prior, int(dcfg["n_test_sbc"]), n_events,
        snr_model, noise, z_max, int(dcfg["seed_test_sbc"]), int(dcfg["n_workers"]), int(dcfg["chunk_size"]),
    )

    # 2. Features + Model 1a (XGBoost isolated)
    print(f"[{stage_label}] Extracting summary features...", flush=True)
    train_feat = extract_catalog_features(train_x)
    val_feat = extract_catalog_features(val_x)
    test_feat = extract_catalog_features(test_x)
    fstd = FeatureStandardizer().fit(train_feat)

    print(f"[{stage_label} M1a] Running isolated XGBoost...", flush=True)
    xgb_metrics = run_xgboost_isolated(
        fstd.transform(train_feat), train_theta,
        fstd.transform(val_feat), val_theta,
        fstd.transform(test_feat), test_theta,
        prior.free_names, seed=int(tcfg["seed"]),
    )
    print(f"[{stage_label} M1a] H0 RMSE={xgb_metrics['H0']['rmse']:.2f}", flush=True)

    # 3. Model 0 (MCMCHBI on benchmark catalogs BEFORE any MPS tensor creation!)
    bench_indices, int_idx, edge_idx = select_benchmark_indices_box(
        test_theta, prior.low, prior.high,
        int(hcfg["n_benchmark_interior"]), int(hcfg["n_benchmark_boundary"]),
    )
    mcmc_cache_path = ckpt_dir / f"{stage_name}_mcmc_hbi_{len(bench_indices)}.pkl"
    mcmc_sig = (
        bench_indices,
        int(hcfg["n_is_samples"]),
        int(hcfg["n_walkers"]),
        int(hcfg["n_burn"]),
        int(hcfg["n_steps"]),
        int(hcfg["n_repeat_audit"]),
    )
    cached_mcmc = None
    if mcmc_cache_path.exists():
        with open(mcmc_cache_path, "rb") as f:
            cand = pickle.load(f)
        if cand.get("signature") == mcmc_sig:
            cached_mcmc = cand
            print(f"[{stage_label} M0] Reusing cached MCMC HBI results ({len(bench_indices)} catalogs)", flush=True)

    if cached_mcmc is None:
        print(f"[{stage_label} M0] Running MCMCHBI on {len(bench_indices)} benchmark catalogs...", flush=True)
        mcmc_engine = MCMCHBI(
            cosmo, snr_model, noise, prior=prior, z_max=z_max, n_is_samples=int(hcfg["n_is_samples"])
        )
        # Single-core timing baseline on catalog 0
        r0 = mcmc_engine.sample_posterior(
            test_x[bench_indices[0]],
            n_walkers=int(hcfg["n_walkers"]),
            n_burn=int(hcfg["n_burn"]),
            n_steps=int(hcfg["n_steps"]),
            is_seed=42,
            mcmc_seed=100,
        )
        hbi_single_sec = float(r0["elapsed_sec"])
        print(
            f"[{stage_label} M0] 1-core catalog 0 done in {hbi_single_sec:.1f}s "
            f"(sigma_lnL={r0['farr_diagnostics']['median_sigma_lnL']:.3f}, "
            f"ESS_min={r0['mcmc_ess_min']:.0f}, max_rhat={max(r0['split_rhat'].values()):.3f})",
            flush=True,
        )
        hbi_results = [r0]
        if len(bench_indices) > 1:
            tasks = [
                (k, test_x[idx], 42 + k, 100 + k)
                for k, idx in enumerate(bench_indices[1:], start=1)
            ]
            with ProcessPoolExecutor(
                max_workers=int(hcfg["n_workers"]),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_mcmc_worker,
                initargs=(
                    snr_model.to_dict(), prior, z_max, int(hcfg["n_is_samples"]),
                    int(hcfg["n_walkers"]), int(hcfg["n_burn"]), int(hcfg["n_steps"]),
                ),
            ) as ex:
                hbi_results.extend(list(ex.map(_eval_mcmc_worker, tasks)))

        # Duplicate MC repeat-variance audit across independent IS seeds (42, 999)
        n_rep = min(int(hcfg["n_repeat_audit"]), len(bench_indices))
        repeat_tasks_seed2 = [
            (k, test_x[bench_indices[k]], 999 + k, 200 + k) for k in range(n_rep)
        ]
        with ProcessPoolExecutor(
            max_workers=min(int(hcfg["n_workers"]), max(1, n_rep)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_mcmc_worker,
            initargs=(
                snr_model.to_dict(), prior, z_max, int(hcfg["n_is_samples"]),
                int(hcfg["n_walkers"]), int(hcfg["n_burn"]), int(hcfg["n_steps"]),
            ),
        ) as ex:
            rep_r2 = list(ex.map(_eval_mcmc_worker, repeat_tasks_seed2))
        med_shifts = {p: [] for p in prior.free_names}
        w68_diffs = {p: [] for p in prior.free_names}
        for k in range(n_rep):
            s1, s2 = hbi_results[k]["summary"], rep_r2[k]["summary"]
            for p in prior.free_names:
                std_avg = max(0.5 * (s1[p]["std"] + s2[p]["std"]), 1e-6)
                med_shifts[p].append(abs(s1[p]["median"] - s2[p]["median"]) / std_avg)
                w68_diffs[p].append(abs(s1[p]["width68"] - s2[p]["width68"]) / max(0.5 * (s1[p]["width68"] + s2[p]["width68"]), 1e-6))
        repeat_audit = {
            "n_catalogs": n_rep,
            "mean_median_shift_sigma": {p: float(np.mean(v)) for p, v in med_shifts.items()},
            "max_median_shift_sigma": {p: float(np.max(v)) for p, v in med_shifts.items()},
            "mean_w68_rel_diff": {p: float(np.mean(v)) for p, v in w68_diffs.items()},
        }
        with open(mcmc_cache_path, "wb") as f:
            pickle.dump(
                {
                    "signature": mcmc_sig,
                    "bench_indices": bench_indices,
                    "int_idx": int_idx,
                    "edge_idx": edge_idx,
                    "hbi_results": hbi_results,
                    "hbi_single_sec": hbi_single_sec,
                    "repeat_audit": repeat_audit,
                },
                f,
            )
    else:
        hbi_results = cached_mcmc["hbi_results"]
        hbi_single_sec = float(cached_mcmc["hbi_single_sec"])
        repeat_audit = cached_mcmc["repeat_audit"]

    # 4. Build & Train Probabilistic Models M1b, M2a, M2b
    x_mean = train_x.mean(axis=(0, 1))
    x_std = train_x.std(axis=(0, 1))
    flow_hidden = tuple(int(v) for v in mcfg["flow_hidden"])
    t_mode = str(mcfg["transform_mode"])

    def _new_summary_model() -> SummaryFlowNPE:
        return SummaryFlowNPE(
            feat_dim=train_feat.shape[1], low=prior.low, high=prior.high,
            hidden_dim=int(mcfg["hidden_dim"]), cond_dim=int(mcfg["cond_dim"]),
            transforms=int(mcfg["transforms"]), bins=int(mcfg["bins"]), flow_hidden=flow_hidden,
            feat_mean=fstd.mean, feat_std=fstd.std, dropout=float(mcfg["summary_dropout"]),
            transform_mode=t_mode,
        )
    def _new_deepsets_model() -> DeepSetsNPE:
        return DeepSetsNPE(
            low=prior.low, high=prior.high, in_dim=4,
            hidden_dim=int(mcfg["hidden_dim"]), cond_dim=int(mcfg["cond_dim"]),
            transforms=int(mcfg["transforms"]), bins=int(mcfg["bins"]), flow_hidden=flow_hidden,
            x_mean=x_mean, x_std=x_std, transform_mode=t_mode,
        )

    def _new_settransformer_model() -> SetTransformerNPE:
        return SetTransformerNPE(
            low=prior.low, high=prior.high, in_dim=4,
            d_model=int(mcfg["st_d_model"]), n_heads=int(mcfg["st_n_heads"]),
            n_inducing=int(mcfg["st_n_inducing"]), n_seeds=int(mcfg["st_n_seeds"]),
            n_isab=int(mcfg["st_n_isab"]), cond_dim=int(mcfg["cond_dim"]),
            dropout=float(mcfg["st_dropout"]),
            transforms=int(mcfg["transforms"]), bins=int(mcfg["bins"]), flow_hidden=flow_hidden,
            x_mean=x_mean, x_std=x_std, transform_mode=t_mode,
        )

    def _fit_or_load(
        m, key: str, tr_in, va_in, tc: NPETrainConfig, permute: bool,
        checkpoint_name: str | None = None,
    ) -> Dict[str, Any]:
        ckpt_p = ckpt_dir / (checkpoint_name or f"{stage_name}_{key}.pt")
        if reuse_checkpoints and ckpt_p.exists():
            print(f"[{stage_label} {key}] Reusing checkpoint {ckpt_p.name}...", flush=True)
            obj = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m.load_state_dict(obj["state_dict"])
            return {
                "best_epoch": int(obj["best_epoch"]),
                "best_val_loss": float(obj["best_val_loss"]),
                "elapsed_sec": float(obj["elapsed_sec"]),
                "n_params": int(sum(p.numel() for p in m.parameters())),
                "checkpoint_path": str(ckpt_p),
            }
        print(f"[{stage_label} {key}] Training on {tc.device}...", flush=True)
        res = train_npe_model(m, tr_in, train_theta, va_in, val_theta, tc, ckpt_p, permute_events=permute)
        return {k: v for k, v in res.items() if k != "history"}

    tc_sum = NPETrainConfig(
        epochs=int(tcfg["epochs"]), batch_size=int(tcfg["batch_size"]), lr=float(tcfg["lr"]),
        min_lr=float(tcfg["min_lr"]), weight_decay=float(tcfg["summary_weight_decay"]),
        grad_clip=float(tcfg["grad_clip"]), warmup_epochs=int(tcfg["warmup_epochs"]),
        patience=int(tcfg["patience"]), device=str(tcfg["summary_device"]), seed=int(tcfg["seed"]),
    )
    tc_ds = NPETrainConfig(
        epochs=int(tcfg["epochs"]), batch_size=int(tcfg["batch_size"]), lr=float(tcfg["lr"]),
        min_lr=float(tcfg["min_lr"]), weight_decay=float(tcfg["weight_decay"]),
        grad_clip=float(tcfg["grad_clip"]), warmup_epochs=int(tcfg["warmup_epochs"]),
        patience=int(tcfg["patience"]), device=str(tcfg["npe_device"]), seed=int(tcfg["seed"]) + 1,
    )
    tc_st = NPETrainConfig(
        epochs=int(tcfg["epochs"]), batch_size=int(tcfg["batch_size"]), lr=float(tcfg["st_lr"]),
        min_lr=float(tcfg["min_lr"]), weight_decay=float(tcfg["st_weight_decay"]),
        grad_clip=float(tcfg["grad_clip"]), warmup_epochs=int(tcfg["warmup_epochs"]),
        patience=int(tcfg["patience"]), device=str(tcfg["npe_device"]), seed=int(tcfg["seed"]) + 2,
    )

    summary_seeds = [int(v) for v in mcfg.get("summary_ensemble_seeds", [tcfg["seed"]])]
    if not summary_seeds:
        raise ValueError("summary_ensemble_seeds must contain at least one seed")
    summary_seeds = list(dict.fromkeys(summary_seeds))
    summary_models = []
    summary_training = []
    for idx, seed in enumerate(summary_seeds):
        model = _new_summary_model()
        checkpoint_name = (
            f"{stage_name}_summary_nsf.pt"
            if idx == 0 and seed == int(tcfg["seed"])
            else f"{stage_name}_summary_nsf_seed{seed}.pt"
        )
        res = _fit_or_load(
            model,
            "summary_nsf" if idx == 0 else f"summary_nsf_seed{seed}",
            train_feat,
            val_feat,
            replace(tc_sum, seed=seed),
            False,
            checkpoint_name=checkpoint_name,
        )
        res["seed"] = seed
        summary_models.append(model)
        summary_training.append(res)
    model_sum = (
        summary_models[0]
        if len(summary_models) == 1
        else SummaryFlowNPEEnsemble(summary_models)
    )
    tr_sum = (
        summary_training[0]
        if len(summary_training) == 1
        else {
            "ensemble_size": len(summary_training),
            "component_seeds": summary_seeds,
            "components": summary_training,
            "n_params": int(sum(item["n_params"] for item in summary_training)),
        }
    )
    deepsets_seeds = [
        int(v) for v in mcfg.get("deepsets_ensemble_seeds", [int(tcfg["seed"]) + 1])
    ]
    if not deepsets_seeds:
        raise ValueError("deepsets_ensemble_seeds must contain at least one seed")
    deepsets_seeds = list(dict.fromkeys(deepsets_seeds))
    deepsets_models = []
    deepsets_training = []
    for idx, seed in enumerate(deepsets_seeds):
        model = _new_deepsets_model()
        checkpoint_name = (
            f"{stage_name}_deepsets_nsf.pt"
            if idx == 0 and seed == int(tcfg["seed"]) + 1
            else f"{stage_name}_deepsets_nsf_seed{seed}.pt"
        )
        res = _fit_or_load(
            model,
            "deepsets_nsf" if idx == 0 else f"deepsets_nsf_seed{seed}",
            train_x,
            val_x,
            replace(tc_ds, seed=seed),
            True,
            checkpoint_name=checkpoint_name,
        )
        res["seed"] = seed
        deepsets_models.append(model)
        deepsets_training.append(res)
    model_ds = (
        deepsets_models[0]
        if len(deepsets_models) == 1
        else DeepSetsNPEEnsemble(deepsets_models)
    )
    tr_ds = (
        deepsets_training[0]
        if len(deepsets_training) == 1
        else {
            "ensemble_size": len(deepsets_training),
            "component_seeds": deepsets_seeds,
            "components": deepsets_training,
            "n_params": int(sum(item["n_params"] for item in deepsets_training)),
        }
    )
    settransformer_seeds = [
        int(v) for v in mcfg.get("settransformer_ensemble_seeds", [int(tcfg["seed"]) + 2])
    ]
    if not settransformer_seeds:
        raise ValueError("settransformer_ensemble_seeds must contain at least one seed")
    settransformer_seeds = list(dict.fromkeys(settransformer_seeds))
    settransformer_models = []
    settransformer_training = []
    for idx, seed in enumerate(settransformer_seeds):
        model = _new_settransformer_model()
        checkpoint_name = (
            f"{stage_name}_settransformer_nsf.pt"
            if idx == 0 and seed == int(tcfg["seed"]) + 2
            else f"{stage_name}_settransformer_nsf_seed{seed}.pt"
        )
        res = _fit_or_load(
            model,
            "settransformer_nsf" if idx == 0 else f"settransformer_nsf_seed{seed}",
            train_x,
            val_x,
            replace(tc_st, seed=seed),
            True,
            checkpoint_name=checkpoint_name,
        )
        res["seed"] = seed
        settransformer_models.append(model)
        settransformer_training.append(res)
    model_st = (
        settransformer_models[0]
        if len(settransformer_models) == 1
        else SetTransformerNPEEnsemble(settransformer_models)
    )
    tr_st = (
        settransformer_training[0]
        if len(settransformer_training) == 1
        else {
            "ensemble_size": len(settransformer_training),
            "component_seeds": settransformer_seeds,
            "components": settransformer_training,
            "n_params": int(sum(item["n_params"] for item in settransformer_training)),
        }
    )

    # 5. Evaluate SBC + Coverage + Point RMSE + Latency + vs MCMC HBI
    eval_specs = [
        ("summary_nsf", "M1b (Summary+NSF)", "Summary\n(M1b)", model_sum, test_feat, "#ff7f0e", "s", 601),
        ("deepsets_nsf", "M2a (DeepSets+NSF)", "DeepSets\n(M2a)", model_ds, test_x, "#1f77b4", "o", 602),
        ("settransformer_nsf", "M2b (SetTrans.+NSF)", "SetTrans\n(M2b)", model_st, test_x, "#2ca02c", "^", 603),
    ]
    sbc_results: Dict[str, Any] = {}
    cmp_results: Dict[str, Any] = {}
    timings_ms: Dict[str, float] = {}
    bench_samples_map: Dict[str, np.ndarray] = {}

    for key, label, short_lbl, m_obj, test_in, col, mk, s_seed in eval_specs:
        print(f"[{stage_label} {key}] Running M=1,000 SBC & Coverage...", flush=True)
        torch.manual_seed(s_seed)
        sfn, lpfn = wrap_npe_callables(m_obj)
        sd = run_sbc_and_coverage(
            sfn, lpfn, test_in, test_theta, prior.free_names, prior.low, prior.high,
            n_post_samples=1000, seed=s_seed,
        )
        sd["point_rmse"] = compute_posterior_median_rmse(m_obj, test_in, test_theta, prior.free_names)
        timings_ms[key] = benchmark_5k_latency_ms(m_obj, test_in[0])
        sbc_results[key] = sd

        with torch.no_grad():
            s_bench, _ = m_obj.cpu().sample_posterior(
                torch.as_tensor(test_in[bench_indices], dtype=torch.float32), n_samples=4000
            )
        bench_s_np = s_bench.cpu().numpy()
        bench_samples_map[key] = bench_s_np
        cmp_results[key] = compare_npe_vs_mcmc_hbi(hbi_results, list(bench_s_np), prior.free_names)

    # Save metrics JSON
    coverage_gate_by_model = {
        key: bool(sbc_results[key]["all_coverage_gates_pass"] and sbc_results[key]["h0_and_tarp_gates_pass"])
        for key in ("summary_nsf", "deepsets_nsf", "settransformer_nsf")
    }
    rank_rejections = {key: holm_rank_rejections(sbc_results[key]["sbc"]) for key in coverage_gate_by_model}
    gates = {key: coverage and not rank_rejections[key] for key, coverage in coverage_gate_by_model.items()}
    metrics_out = {
        "stage_name": stage_name,
        "param_names": list(prior.free_names),
        "quality_gate": {
            "coverage_gates": coverage_gate_by_model,
            "rank_rejections_holm": rank_rejections,
            "model_gates": gates,
            "all_models_pass": all(gates.values()),
            "representation_comparison_allowed": all(gates.values()),
            "rule": "Every model must pass marginal and TARP coverage and exhibit no Holm-adjusted SBC rank departure before interpreting comparisons.",
        },
        "training": {"summary_nsf": tr_sum, "deepsets_nsf": tr_ds, "settransformer_nsf": tr_st},
        "xgb_point_metrics": xgb_metrics,
        "sbc_summary_nsf": strip_ranks(sbc_results["summary_nsf"]),
        "sbc_deepsets_nsf": strip_ranks(sbc_results["deepsets_nsf"]),
        "sbc_settransformer_nsf": strip_ranks(sbc_results["settransformer_nsf"]),
        "hbi_comparison_summary_nsf": cmp_results["summary_nsf"],
        "hbi_comparison_deepsets_nsf": cmp_results["deepsets_nsf"],
        "hbi_comparison_settransformer_nsf": cmp_results["settransformer_nsf"],
        "mcmc_hbi_diagnostics": {
            "integration_mode": "deterministic_boundary_aligned_gl",
            "n_catalogs": len(hbi_results),
            "hbi_single_sec": hbi_single_sec,
            "median_sigma_lnL": 0.0,
            "max_sigma_lnL": 0.0,
            "min_mcmc_ess": float(np.min([r["mcmc_ess_min"] for r in hbi_results])),
            "max_split_rhat": float(np.max([max(r["split_rhat"].values()) for r in hbi_results])),
            "repeat_mc_variance": repeat_audit,
        },
        "timing": {
            "hbi_single_sec": hbi_single_sec,
            "summary_5k_ms": timings_ms["summary_nsf"],
            "deepsets_5k_ms": timings_ms["deepsets_nsf"],
            "settransformer_5k_ms": timings_ms["settransformer_nsf"],
        },
        "bench_global_indices": bench_indices,
    }
    with open(out_dir / f"{stage_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    # Plots:
    # 1. Coverage Grid
    plot_coverage_grid(
        [(lbl, sbc_results[k], col, mk) for k, lbl, _, _, _, col, mk, _ in eval_specs],
        prior.free_names,
        f"{stage_label} Empirical Coverage vs. 95% Clopper-Pearson CIs",
        out_dir / f"exp2_{stage_name}_sbc_coverage.png",
    )

    # 2. Corner Overlay on interior catalog 0 (or selected key subset)
    corner_idx = [list(prior.free_names).index(p) for p in corner_param_names]
    plot_corner_overlay(
        [
            ("Model 0: MCMC HBI", hbi_results[0]["samples"], "black"),
            ("Model 2a: DeepSets+NSF", bench_samples_map["deepsets_nsf"][0], "#1f77b4"),
            ("Model 2b: SetTransformer+NSF", bench_samples_map["settransformer_nsf"][0], "#2ca02c"),
        ],
        truth=test_theta[bench_indices[0]],
        param_indices=corner_idx,
        param_names=prior.free_names,
        title=f"{stage_label} Joint Posterior Corner Overlay (Benchmark Catalog #{bench_indices[0]})",
        out_path=out_dir / f"exp2_{stage_name}_corner_overlay.png",
    )

    # 3. HBI Agreement + Summary Table
    plot_highd_hbi_agreement_and_summary(
        stage_label=stage_label,
        param_names=prior.free_names,
        hbi_results=hbi_results,
        repeat_audit=repeat_audit,
        hbi_single_sec=hbi_single_sec,
        cmp_map=[(lbl, cmp_results[k], col, mk) for k, lbl, _, _, _, col, mk, _ in eval_specs],
        sbc_map=[(slbl, sbc_results[k], timings_ms[k]) for k, _, slbl, _, _, _, _, _ in eval_specs],
        xgb_metrics=xgb_metrics,
        out_path=out_dir / f"exp2_{stage_name}_hbi_agreement.png",
    )

    return metrics_out
