"""Phase 2 Execution Script: Stage A (2D) Grid HBI, Baselines, DeepSets NPE, SBC & Exp 2 Figures."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom
import torch
import yaml

from spectral_siren_npe.baselines import SummaryFlowNPE, run_xgboost_isolated
from spectral_siren_npe.calibration import (
    binomial_ci_clopper_pearson,
    compare_npe_vs_hbi_2d,
    run_sbc_and_coverage,
)
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.features import FeatureStandardizer, extract_catalog_features
from spectral_siren_npe.hbi import GridHBI2D, run_grid_refinement_audit
from spectral_siren_npe.models import DeepSetsNPE
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.simulator import simulate_dataset_hdf5
from spectral_siren_npe.train import NPETrainConfig, train_npe_model


_HBI_WORKER_CTX: Dict[str, GridHBI2D] = {}


def _init_hbi_worker(
    cosmo: CosmologyTable,
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    prior,
    z_max: float,
    n_H0: int,
    n_mu: int,
) -> None:
    _HBI_WORKER_CTX["engine"] = GridHBI2D(
        cosmo, snr_model, noise, prior=prior, z_max=z_max, n_H0=n_H0, n_mu=n_mu
    )


def _eval_hbi_worker(x_cat: np.ndarray) -> Dict[str, Any]:
    return _HBI_WORKER_CTX["engine"].evaluate_posterior(x_cat)


plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_or_generate_split(
    h5_path: Path,
    prior,
    n_catalogs: int,
    n_events: int,
    snr_model: DetectorSNRModel,
    noise: ObservationNoiseKernel,
    z_max: float,
    seed: int,
    n_workers: int,
    chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if h5_path.exists():
        with h5py.File(h5_path, "r") as f:
            if (
                int(f.attrs.get("n_catalogs", -1)) == int(n_catalogs)
                and int(f.attrs.get("n_events", -1)) == int(n_events)
                and int(f.attrs.get("seed", -1)) == int(seed)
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
        seed=seed,
        n_workers=n_workers,
        chunk_size=chunk_size,
    )
    dt = time.perf_counter() - t0
    print(f"[Data] Generated {h5_path.name} in {dt:.1f}s ({h5_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    with h5py.File(h5_path, "r") as f:
        return f["theta"][:], f["x"][:]


def select_benchmark_indices(
    test_theta: np.ndarray, n_interior: int = 20, n_boundary: int = 5
) -> List[int]:
    """Select interior + near-prior-boundary indices from test holdout."""
    h0 = test_theta[:, 0]
    mu = test_theta[:, 1]
    is_edge = (h0 < 47.0) | (h0 > 113.0) | (mu < 27.5) | (mu > 42.5)
    edge_idx = np.flatnonzero(is_edge)[:n_boundary].tolist()
    int_idx = np.flatnonzero(~is_edge)[:n_interior].tolist()
    return int_idx + edge_idx


def _contour_levels_2d(pdf: np.ndarray, levels: Tuple[float, ...] = (0.68, 0.95)) -> List[float]:
    flat = np.sort(pdf.ravel())[::-1]
    cdf = np.cumsum(flat) / max(np.sum(flat), 1e-300)
    out = []
    for lv in sorted(levels, reverse=True):
        idx = int(np.searchsorted(cdf, lv))
        out.append(float(flat[min(idx, flat.size - 1)]))
    return sorted(out)


def evaluate_npe_on_grid_2d(
    model,
    inputs_batch: np.ndarray,
    H0_grid: np.ndarray,
    mu_grid: np.ndarray,
    batch_size: int = 5,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Evaluate exact NPE posterior PDF on 2D (H0, mu_m) grid in catalog chunks."""
    HH, MM = np.meshgrid(H0_grid, mu_grid, indexing="ij")
    pts = np.stack([HH.ravel(), MM.ravel()], axis=-1).astype(np.float32)  # (G^2, 2)
    B = inputs_batch.shape[0]
    pts_base = torch.from_numpy(pts)[:, None, :]
    model.eval()
    pdfs: List[np.ndarray] = []
    with torch.no_grad():
        for st in range(0, B, batch_size):
            ed = min(st + batch_size, B)
            sub_B = ed - st
            x_t = torch.as_tensor(inputs_batch[st:ed], dtype=torch.float32)
            pts_t = pts_base.expand(-1, sub_B, -1)
            lp = model.log_prob(pts_t, x_t, n_z_mc=4096).cpu().numpy()  # (G^2, sub_B)
            for b in range(sub_B):
                raw = np.where(np.isfinite(lp[:, b]), np.exp(lp[:, b] - np.max(lp[:, b])), 0.0)
                grid = raw.reshape(H0_grid.size, mu_grid.size)
                norm = float(np.trapezoid(np.trapezoid(grid, mu_grid, axis=1), H0_grid))
                pdfs.append(grid / max(norm, 1e-300))
    return pts, pdfs


def plot_sbc_ranks(
    sbc_sum: Dict[str, Any],
    sbc_ds: Dict[str, Any],
    out_path: Path,
) -> None:
    m_cat = sbc_ds["m_catalogs"]
    n_bins = 20
    exp_cnt = m_cat / float(n_bins)
    lo_95, hi_95 = binom.ppf([0.025, 0.975], m_cat, 1.0 / n_bins)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    rows = [("Model 1b: Summary + NSF", sbc_sum, "#ff7f0e"), ("Model 2a: DeepSets + NSF", sbc_ds, "#1f77b4")]
    cols = [("H0", r"$H_0$"), ("mu_m", r"$\mu_m$")]

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.86

    for r_i, (r_label, sbc_d, col) in enumerate(rows):
        for c_i, (pname, p_tex) in enumerate(cols):
            ax = axes[r_i, c_i]
            cnts = np.asarray(sbc_d["sbc"][pname]["hist_counts"], dtype=float)
            ks_p = sbc_d["sbc"][pname]["ks_pvalue"]
            chi_p = sbc_d["sbc"][pname]["chi2_pvalue"]
            ax.axhspan(lo_95, hi_95, color="gray", alpha=0.22, label="95% Binomial Band" if (r_i == 0 and c_i == 0) else None)
            ax.axhline(exp_cnt, color="k", ls="--", lw=1.1, label="Uniform Expected" if (r_i == 0 and c_i == 0) else None)
            ax.bar(centers, cnts, width=width, color=col, alpha=0.80, edgecolor="white", lw=0.6)
            ax.set_title(f"{r_label} — {p_tex} (KS p={ks_p:.3f}, " + r"$\chi^2$" + f" p={chi_p:.3f})")
            if r_i == 1:
                ax.set_xlabel("Normalized SBC Rank")
            if c_i == 0:
                ax.set_ylabel(f"Count (M={m_cat})")
            ax.set_ylim(0, max(hi_95 * 1.35, float(np.max(cnts)) * 1.15))
            if r_i == 0 and c_i == 0:
                ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(f"Stage A (2D, N=150) Simulation-Based Calibration (M={m_cat} Independent Holdouts)", y=1.01, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_curves(
    sbc_sum: Dict[str, Any],
    sbc_ds: Dict[str, Any],
    out_path: Path,
) -> None:
    m_cat = sbc_ds["m_catalogs"]
    nom_grid = np.linspace(0.05, 0.98, 60)
    ci_lo = [binomial_ci_clopper_pearson(int(round(p * m_cat)), m_cat)[0] for p in nom_grid]
    ci_hi = [binomial_ci_clopper_pearson(int(round(p * m_cat)), m_cat)[1] for p in nom_grid]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    specs = [
        ("H0", r"$H_0$ Marginal Coverage", False),
        ("mu_m", r"$\mu_m$ Marginal Coverage", False),
        ("tarp", "2D Joint TARP Coverage", True),
    ]

    for ax, (key, title, is_tarp) in zip(axes, specs):
        ax.fill_between(nom_grid * 100, np.array(ci_lo) * 100, np.array(ci_hi) * 100,
                        color="gray", alpha=0.22, label="95% Clopper–Pearson Band")
        ax.plot([0, 100], [0, 100], "k--", lw=1.2, label="Ideal Calibration")

        for label, sbc_d, col, mk in [
            ("Model 1b (Summary+NSF)", sbc_sum, "#ff7f0e", "s"),
            ("Model 2a (DeepSets+NSF)", sbc_ds, "#1f77b4", "o"),
        ]:
            curve = sbc_d["tarp"]["curve"] if is_tarp else sbc_d["marginal_coverage"][key]["curve"]
            xs = [c["nominal"] * 100 for c in curve]
            ys = [c["empirical"] * 100 for c in curve]
            ax.plot(xs, ys, f"{mk}-", color=col, lw=1.8, ms=4.5, label=label)

        for gx in (50, 68, 90):
            ax.axvline(gx, color="silver", ls=":", lw=0.9)
        ax.set_xlim(5, 98)
        ax.set_ylim(5, 98)
        ax.set_xlabel("Nominal Credible Level [%]")
        ax.set_ylabel("Empirical Coverage [%]")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(f"Stage A Empirical Coverage vs. 95% Binomial CIs (M={m_cat}, N=150)", y=1.02, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hbi_overlays(
    hbi_results: List[Dict[str, Any]],
    pdf_sum_list: List[np.ndarray],
    pdf_ds_list: List[np.ndarray],
    true_thetas: np.ndarray,
    selected_local_indices: List[int],
    bench_global_indices: List[int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.6), sharex=True, sharey=True)
    for ax, loc_i in zip(axes.ravel(), selected_local_indices):
        hbi_r = hbi_results[loc_i]
        H0_g = hbi_r["H0_grid"]
        mu_g = hbi_r["mu_grid"]
        MU, HH = np.meshgrid(mu_g, H0_g)
        pdf_hbi = hbi_r["post_pdf"]
        pdf_ds = pdf_ds_list[loc_i]
        pdf_sum = pdf_sum_list[loc_i]
        th = true_thetas[loc_i]

        ax.contourf(MU, HH, pdf_hbi, levels=16, cmap="Greys", alpha=0.55)
        ax.contour(MU, HH, pdf_hbi, levels=_contour_levels_2d(pdf_hbi, (0.68, 0.95)),
                   colors="black", linewidths=[1.4, 2.1], linestyles=["-", "-"])
        ax.contour(MU, HH, pdf_ds, levels=_contour_levels_2d(pdf_ds, (0.68, 0.95)),
                   colors="#1f77b4", linewidths=[1.4, 2.1], linestyles=["--", "--"])
        ax.contour(MU, HH, pdf_sum, levels=_contour_levels_2d(pdf_sum, (0.68,)),
                   colors="#ff7f0e", linewidths=1.6, linestyles=":")
        ax.scatter([th[1]], [th[0]], marker="*", s=150, color="gold", edgecolors="black", zorder=6)

        gid = bench_global_indices[loc_i]
        is_edge = (th[0] < 47.0) or (th[0] > 113.0) or (th[1] < 27.5) or (th[1] > 42.5)
        tag = "Boundary" if is_edge else "Interior"
        ax.set_title(rf"#{gid} [{tag}] Truth: $H_0={th[0]:.1f}, \mu_m={th[1]:.1f}$", fontsize=9.8)
        ax.set_xlim(25.0, 45.0)
        ax.set_ylim(40.0, 120.0)

    for ax in axes[1, :]:
        ax.set_xlabel(r"$\mu_m\ [M_\odot]$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")

    # Shared legend on top
    handles = [
        plt.Line2D([], [], color="black", lw=2.0, ls="-", label="Model 0: Exact 2D Grid HBI (68%, 95%)"),
        plt.Line2D([], [], color="#1f77b4", lw=2.0, ls="--", label="Model 2a: DeepSets + NSF (68%, 95%)"),
        plt.Line2D([], [], color="#ff7f0e", lw=1.8, ls=":", label="Model 1b: Summary + NSF (68%)"),
        plt.Line2D([], [], color="gold", marker="*", markersize=11, markeredgecolor="black", ls="None", label="True Parameters"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), frameon=True, fontsize=9.2)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hbi_agreement_and_summary(
    cmp_ds: Dict[str, Any],
    cmp_sum: Dict[str, Any],
    xgb_metrics: Dict[str, Any],
    sbc_sum: Dict[str, Any],
    sbc_ds: Dict[str, Any],
    timing: Dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(13.8, 9.4), gridspec_kw={"width_ratios": [1.0, 1.22]}
    )

    # 1. H0 median vs HBI
    ax = axes[0, 0]
    hbi_m = [c["hbi_H0_med"] for c in cmp_ds["per_catalog"]]
    ds_m = [c["npe_H0_med"] for c in cmp_ds["per_catalog"]]
    sum_m = [c["npe_H0_med"] for c in cmp_sum["per_catalog"]]
    ax.plot([40, 120], [40, 120], "k--", lw=1.2)
    ax.scatter(hbi_m, sum_m, s=34, alpha=0.80, marker="s", color="#ff7f0e", label=f"Summary+NSF (err={cmp_sum['mean_med_err_H0_sigma']:.2f}" + r"$\sigma$)")
    ax.scatter(hbi_m, ds_m, s=36, alpha=0.88, marker="o", color="#1f77b4", label=f"DeepSets+NSF (err={cmp_ds['mean_med_err_H0_sigma']:.2f}" + r"$\sigma$)")
    ax.set_xlabel(r"Exact 2D Grid HBI $H_0$ Median")
    ax.set_ylabel(r"NPE $H_0$ Median")
    ax.set_title(r"$H_0$ Posterior Median Agreement (25 Catalogs)")
    ax.legend()

    # 2. H0 68% CI width vs HBI
    ax = axes[0, 1]
    hbi_w = [c["hbi_H0_w68"] for c in cmp_ds["per_catalog"]]
    ds_w = [c["npe_H0_w68"] for c in cmp_ds["per_catalog"]]
    sum_w = [c["npe_H0_w68"] for c in cmp_sum["per_catalog"]]
    lim_w = max(max(hbi_w), max(ds_w), max(sum_w)) * 1.1
    ax.plot([0, lim_w], [0, lim_w], "k--", lw=1.2)
    ax.scatter(hbi_w, sum_w, s=34, alpha=0.80, marker="s", color="#ff7f0e", label=f"Summary+NSF (ratio={cmp_sum['mean_w68_ratio_H0']:.3f})")
    ax.scatter(hbi_w, ds_w, s=36, alpha=0.88, marker="o", color="#1f77b4", label=f"DeepSets+NSF (ratio={cmp_ds['mean_w68_ratio_H0']:.3f})")
    ax.set_xlabel(r"Exact 2D Grid HBI $H_0$ 68% Width")
    ax.set_ylabel(r"NPE $H_0$ 68% Width")
    ax.set_title(r"$H_0$ 68% Credible Interval Width Agreement")
    ax.legend()

    # 3. mu_m median vs HBI
    ax = axes[1, 0]
    hbi_mu = [c["hbi_mu_med"] for c in cmp_ds["per_catalog"]]
    ds_mu = [c["npe_mu_med"] for c in cmp_ds["per_catalog"]]
    sum_mu = [c["npe_mu_med"] for c in cmp_sum["per_catalog"]]
    ax.plot([25, 45], [25, 45], "k--", lw=1.2)
    ax.scatter(hbi_mu, sum_mu, s=34, alpha=0.80, marker="s", color="#ff7f0e", label=f"Summary+NSF (W1={cmp_sum['mean_w1_mu_sigma']:.3f}" + r"$\sigma$)")
    ax.scatter(hbi_mu, ds_mu, s=36, alpha=0.88, marker="o", color="#1f77b4", label=f"DeepSets+NSF (W1={cmp_ds['mean_w1_mu_sigma']:.3f}" + r"$\sigma$)")
    ax.set_xlabel(r"Exact 2D Grid HBI $\mu_m$ Median")
    ax.set_ylabel(r"NPE $\mu_m$ Median")
    ax.set_title(r"$\mu_m$ Posterior Median Agreement")
    ax.legend()

    # 4. Quantitative Summary Panel (ELPD, KL Gain, W1, Inference Time)
    ax = axes[1, 1]
    ax.axis("off")
    rows = [
        ["Metric (Stage A, N=150)", "Grid HBI\n(M0)", "XGBoost\n(M1a)", "Summary\n+NSF (M1b)", "DeepSets\n+NSF (M2a)"],
        ["Calibration Gate (M=1k)", "Exact Ref.", "Point Only", "PASS" if sbc_sum["all_coverage_gates_pass"] else "FAIL", "PASS" if sbc_ds["all_coverage_gates_pass"] else "FAIL"],
        ["H0 68% Width [km/s/Mpc]", "—", "—", f"{sbc_sum['marginal_coverage']['H0']['width68_median']:.2f}", f"{sbc_ds['marginal_coverage']['H0']['width68_median']:.2f}"],
        ["mu_m 68% Width [Msun]", "—", "—", f"{sbc_sum['marginal_coverage']['mu_m']['width68_median']:.2f}", f"{sbc_ds['marginal_coverage']['mu_m']['width68_median']:.2f}"],
        ["ELPD (log q at Truth)", "—", "—", f"{sbc_sum['elpd_mean']:.3f}", f"{sbc_ds['elpd_mean']:.3f}"],
        ["KL Info Gain [nats]", "—", "—", f"{sbc_sum['kl_info_gain_mean_nats']:.3f}", f"{sbc_ds['kl_info_gain_mean_nats']:.3f}"],
        ["H0 Point RMSE [km/s/Mpc]", "—", f"{xgb_metrics['H0']['rmse']:.2f}", f"{sbc_sum['point_rmse']['H0']:.2f}", f"{sbc_ds['point_rmse']['H0']:.2f}"],
        ["vs HBI W1 (H0 / mu_m) [sig]", "0 / 0", "—", f"{cmp_sum['mean_w1_H0_sigma']:.3f} / {cmp_sum['mean_w1_mu_sigma']:.3f}", f"{cmp_ds['mean_w1_H0_sigma']:.3f} / {cmp_ds['mean_w1_mu_sigma']:.3f}"],
        ["vs HBI 2D JSD [nats]", "0", "—", f"{cmp_sum['mean_jsd_2d_nats']:.4f}", f"{cmp_ds['mean_jsd_2d_nats']:.4f}"],
        ["Inference (5k samples)", f"{timing['hbi_single_sec']:.2f} s", "<1 ms", f"{timing['summary_5k_ms']:.1f} ms", f"{timing['deepsets_5k_ms']:.1f} ms"],
    ]
    tbl = ax.table(
        cellText=rows[1:],
        colLabels=rows[0],
        colWidths=[0.35, 0.14, 0.14, 0.185, 0.185],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 1.65)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#eaeaf2")
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * 1.4)
        if c == 0:
            cell.get_text().set_ha("left")
            cell.PAD = 0.04
    ax.set_title("Stage A Quantitative Summary & Inference Speedup", pad=10)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Stage A (2D) Grid HBI & NPE Verification")
    parser.add_argument(
        "--reuse-deepsets",
        action="store_true",
        help="Reuse existing stage_a_deepsets_nsf.pt checkpoint if present.",
    )
    args = parser.parse_args()

    with open("configs/stage_a_2d.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["output_dir"])
    ds_dir = Path(cfg["dataset_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    prior = STAGE_PRIORS["stage_a"]
    z_max = float(cfg["z_max"])
    n_events = int(cfg["n_events"])
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel.from_yaml(cfg["calibrated_snr_yaml"])
    noise = ObservationNoiseKernel()

    # 1. Generate / load datasets
    dcfg = cfg["datasets"]
    train_theta, train_x = load_or_generate_split(
        ds_dir / "stage_a_n150_train.h5", prior, int(dcfg["n_train"]), n_events,
        snr_model, noise, z_max, int(dcfg["seed_train"]), int(dcfg["n_workers"]), int(dcfg["chunk_size"])
    )
    val_theta, val_x = load_or_generate_split(
        ds_dir / "stage_a_n150_val.h5", prior, int(dcfg["n_val"]), n_events,
        snr_model, noise, z_max, int(dcfg["seed_val"]), int(dcfg["n_workers"]), int(dcfg["chunk_size"])
    )
    test_theta, test_x = load_or_generate_split(
        ds_dir / "stage_a_n150_test_sbc.h5", prior, int(dcfg["n_test_sbc"]), n_events,
        snr_model, noise, z_max, int(dcfg["seed_test_sbc"]), int(dcfg["n_workers"]), int(dcfg["chunk_size"])
    )

    # 2. Extract summary features once for Model 1a & 1b
    print("[Features] Extracting summary features for train/val/test...", flush=True)
    t_f0 = time.perf_counter()
    train_feat = extract_catalog_features(train_x)
    val_feat = extract_catalog_features(val_x)
    test_feat = extract_catalog_features(test_x)
    feat_std = FeatureStandardizer().fit(train_feat)
    print(f"[Features] Extracted dim={train_feat.shape[1]} in {time.perf_counter()-t_f0:.2f}s", flush=True)

    # 3. Model 0: 2D Grid HBI Refinement & 25-Catalog Benchmark
    hcfg = cfg["hbi"]
    res_list = [int(r) for r in hcfg["refinement_resolutions"]]
    n_ref_cat = int(hcfg["n_refinement_catalogs"])
    refine_path = out_dir / "grid_refinement_audit.json"
    refine_audit = None
    if refine_path.exists():
        with open(refine_path, "r", encoding="utf-8") as f:
            cand = json.load(f)
        if cand.get("resolutions") == res_list and int(cand.get("n_catalogs", -1)) == n_ref_cat:
            refine_audit = cand
            print(f"[HBI] Reusing existing refinement audit ({refine_audit['overall_max_rel_err_finest']:.4%})", flush=True)
    if refine_audit is None:
        print("[HBI] Running 2D Grid Refinement Audit (60 -> 120 -> 240) across 4 workers...", flush=True)
        refine_audit = run_grid_refinement_audit(
            cosmo, snr_model, noise,
            [test_x[i] for i in range(n_ref_cat)],
            prior=prior, z_max=z_max,
            resolutions=tuple(res_list),
            n_workers=4,
        )
        with open(refine_path, "w", encoding="utf-8") as f:
            json.dump(refine_audit, f, indent=2)
        print(f"[HBI] Refinement max rel err (120->240): {refine_audit['overall_max_rel_err_finest']:.4%}", flush=True)

    bench_indices = select_benchmark_indices(
        test_theta, int(hcfg["n_benchmark_interior"]), int(hcfg["n_benchmark_boundary"])
    )
    n_h0_g, n_mu_g = int(hcfg["n_H0"]), int(hcfg["n_mu"])
    hbi_engine = GridHBI2D(
        cosmo, snr_model, noise, prior=prior, z_max=z_max, n_H0=n_h0_g, n_mu=n_mu_g
    )
    hbi_cache_path = ckpt_dir / "stage_a_hbi_benchmark_25.pkl"
    if hbi_cache_path.exists():
        with open(hbi_cache_path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("bench_indices") == bench_indices and cached.get("grid") == (n_h0_g, n_mu_g):
            hbi_results = cached["hbi_results"]
            hbi_single_sec = float(cached["hbi_single_sec"])
            print(f"[HBI] Reusing cached {len(bench_indices)} HBI results (1-core={hbi_single_sec:.2f}s)", flush=True)
        else:
            cached = None
    else:
        cached = None

    if cached is None:
        print(f"[HBI] Evaluating 2D Grid HBI ({n_h0_g}x{n_mu_g}) on {len(bench_indices)} benchmark catalogs...", flush=True)
        # Time the first 2 catalogs sequentially on 1 core for an uncontended single-catalog latency baseline
        n_seq = min(2, len(bench_indices))
        hbi_seq = [hbi_engine.evaluate_posterior(test_x[idx]) for idx in bench_indices[:n_seq]]
        hbi_single_sec = float(np.mean([r["elapsed_sec"] for r in hbi_seq]))
        if len(bench_indices) > n_seq:
            rem_cats = [test_x[idx] for idx in bench_indices[n_seq:]]
            with ProcessPoolExecutor(
                max_workers=4,
                initializer=_init_hbi_worker,
                initargs=(cosmo, snr_model, noise, prior, z_max, n_h0_g, n_mu_g),
            ) as ex:
                hbi_rem = list(ex.map(_eval_hbi_worker, rem_cats))
            hbi_results = hbi_seq + hbi_rem
        else:
            hbi_results = hbi_seq
        with open(hbi_cache_path, "wb") as f:
            pickle.dump(
                {
                    "bench_indices": bench_indices,
                    "grid": (n_h0_g, n_mu_g),
                    "hbi_results": hbi_results,
                    "hbi_single_sec": hbi_single_sec,
                },
                f,
            )
        print(f"[HBI] Mean single-catalog 2D Grid HBI time (1-core baseline): {hbi_single_sec:.2f}s", flush=True)

    # 4. Model 1a: XGBoost Point Estimator (isolated subprocess avoids macOS libomp clashes)
    print("[Model 1a] Training XGBoost point regressors (isolated subprocess)...", flush=True)
    xgb_metrics = run_xgboost_isolated(
        feat_std.transform(train_feat),
        train_theta,
        feat_std.transform(val_feat),
        val_theta,
        feat_std.transform(test_feat),
        test_theta,
        prior.free_names,
        seed=int(cfg["training"]["seed"]),
    )
    print(f"[Model 1a] XGBoost test metrics: {json.dumps(xgb_metrics)}", flush=True)

    # 5. Model 1b (Summary + NSF) and Model 2a (DeepSets + NSF)
    mcfg = cfg["model"]
    tcfg_raw = cfg["training"]
    tcfg = NPETrainConfig(
        epochs=int(tcfg_raw["epochs"]),
        batch_size=int(tcfg_raw["batch_size"]),
        lr=float(tcfg_raw["lr"]),
        min_lr=float(tcfg_raw["min_lr"]),
        weight_decay=float(tcfg_raw["weight_decay"]),
        grad_clip=float(tcfg_raw["grad_clip"]),
        warmup_epochs=int(tcfg_raw["warmup_epochs"]),
        patience=int(tcfg_raw["patience"]),
        device=str(tcfg_raw["device"]),
        seed=int(tcfg_raw["seed"]),
    )

    tcfg_sum = NPETrainConfig(
        epochs=int(tcfg_raw["epochs"]),
        batch_size=int(tcfg_raw["batch_size"]),
        lr=float(tcfg_raw["lr"]),
        min_lr=float(tcfg_raw["min_lr"]),
        weight_decay=float(tcfg_raw.get("summary_weight_decay", 0.001)),
        grad_clip=float(tcfg_raw["grad_clip"]),
        warmup_epochs=int(tcfg_raw["warmup_epochs"]),
        patience=int(tcfg_raw["patience"]),
        device=str(tcfg_raw["device"]),
        seed=int(tcfg_raw["seed"]),
    )

    print("[Model 1b] Training Summary + NSF (regularized)...", flush=True)
    model_sum = SummaryFlowNPE(
        feat_dim=train_feat.shape[1],
        low=prior.low,
        high=prior.high,
        hidden_dim=int(mcfg["hidden_dim"]),
        cond_dim=int(mcfg["cond_dim"]),
        transforms=int(mcfg["transforms"]),
        bins=int(mcfg["bins"]),
        flow_hidden=tuple(int(x) for x in mcfg["flow_hidden"]),
        feat_mean=feat_std.mean,
        feat_std=feat_std.std,
        dropout=float(mcfg.get("summary_dropout", 0.15)),
    )
    tr_sum_info = train_npe_model(
        model_sum, train_feat, train_theta, val_feat, val_theta,
        tcfg_sum, ckpt_dir / "stage_a_summary_nsf.pt", permute_events=False
    )

    x_mean = train_x.mean(axis=(0, 1))
    x_std = train_x.std(axis=(0, 1))
    model_ds = DeepSetsNPE(
        low=prior.low,
        high=prior.high,
        in_dim=4,
        hidden_dim=int(mcfg["hidden_dim"]),
        cond_dim=int(mcfg["cond_dim"]),
        transforms=int(mcfg["transforms"]),
        bins=int(mcfg["bins"]),
        flow_hidden=tuple(int(x) for x in mcfg["flow_hidden"]),
        x_mean=x_mean,
        x_std=x_std,
    )
    ds_ckpt_path = ckpt_dir / "stage_a_deepsets_nsf.pt"
    if args.reuse_deepsets and ds_ckpt_path.exists():
        print(f"[Model 2a] Reusing existing checkpoint {ds_ckpt_path.name}...", flush=True)
        ckpt_obj = torch.load(ds_ckpt_path, map_location="cpu", weights_only=False)
        model_ds.load_state_dict(ckpt_obj["state_dict"])
        tr_ds_info = {
            "best_epoch": int(ckpt_obj["best_epoch"]),
            "best_val_loss": float(ckpt_obj["best_val_loss"]),
            "elapsed_sec": float(ckpt_obj["elapsed_sec"]),
            "n_params": int(sum(p.numel() for p in model_ds.parameters())),
            "checkpoint_path": str(ds_ckpt_path),
        }
    else:
        print("[Model 2a] Training DeepSets + NSF...", flush=True)
        tr_ds_info = train_npe_model(
            model_ds, train_x, train_theta, val_x, val_theta,
            tcfg, ds_ckpt_path, permute_events=True
        )

    # 6. M = 1,000 Independent SBC & Coverage Evaluation
    def _wrap_sample(m):
        m.eval()
        def _fn(inp_np: np.ndarray, n_samp: int):
            with torch.no_grad():
                s, zb = m.sample_posterior(torch.as_tensor(inp_np, dtype=torch.float32), n_samples=n_samp)
                return s.cpu().numpy(), zb.cpu().numpy()
        return _fn

    def _wrap_lp(m):
        m.eval()
        def _fn(th_np: np.ndarray, inp_np: np.ndarray, zb_np: np.ndarray):
            with torch.no_grad():
                lp = m.log_prob(
                    torch.as_tensor(th_np, dtype=torch.float32),
                    torch.as_tensor(inp_np, dtype=torch.float32),
                    z_box=torch.as_tensor(zb_np, dtype=torch.float32),
                )
                return lp.cpu().numpy()
        return _fn

    print("[Calibration] Running M=1,000 SBC & Coverage for Model 1b and Model 2a...", flush=True)
    sbc_sum = run_sbc_and_coverage(
        _wrap_sample(model_sum), _wrap_lp(model_sum),
        test_feat, test_theta, prior.free_names, prior.low, prior.high,
        n_post_samples=1000, seed=501
    )
    sbc_ds = run_sbc_and_coverage(
        _wrap_sample(model_ds), _wrap_lp(model_ds),
        test_x, test_theta, prior.free_names, prior.low, prior.high,
        n_post_samples=1000, seed=502
    )

    # Also compute posterior median point RMSE on M=1,000 holdout for direct comparison with XGBoost
    def _post_median_rmse(m, inp_np):
        m.eval()
        preds = []
        with torch.no_grad():
            for st in range(0, len(inp_np), 128):
                s, _ = m.sample_posterior(torch.as_tensor(inp_np[st:st+128], dtype=torch.float32), n_samples=1000)
                preds.append(np.median(s.cpu().numpy(), axis=1))
        pred = np.concatenate(preds, axis=0)
        return {
            name: float(np.sqrt(np.mean((pred[:, j] - test_theta[:, j]) ** 2)))
            for j, name in enumerate(prior.free_names)
        }

    sbc_sum["point_rmse"] = _post_median_rmse(model_sum, test_feat)
    sbc_ds["point_rmse"] = _post_median_rmse(model_ds, test_x)

    # 7. Inference speed benchmark (5,000 samples for 1 catalog)
    def _time_5k(m, single_inp):
        m.eval()
        x1 = torch.as_tensor(single_inp[None, ...], dtype=torch.float32)
        with torch.no_grad():
            _ = m.sample_posterior(x1, n_samples=5000)
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                _ = m.sample_posterior(x1, n_samples=5000)
                times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    timing = {
        "hbi_single_sec": hbi_single_sec,
        "summary_5k_ms": _time_5k(model_sum, test_feat[0]),
        "deepsets_5k_ms": _time_5k(model_ds, test_x[0]),
    }

    # 8. 25-catalog HBI comparison
    bench_x = test_x[bench_indices]
    bench_feat = test_feat[bench_indices]
    bench_theta = test_theta[bench_indices]
    with torch.no_grad():
        s_sum_b, _ = model_sum.sample_posterior(torch.as_tensor(bench_feat, dtype=torch.float32), n_samples=4000)
        s_ds_b, _ = model_ds.sample_posterior(torch.as_tensor(bench_x, dtype=torch.float32), n_samples=4000)
    _, pdf_sum_b = evaluate_npe_on_grid_2d(model_sum, bench_feat, hbi_engine.H0_grid, hbi_engine.mu_grid)
    _, pdf_ds_b = evaluate_npe_on_grid_2d(model_ds, bench_x, hbi_engine.H0_grid, hbi_engine.mu_grid)

    cmp_sum = compare_npe_vs_hbi_2d(hbi_results, list(s_sum_b.cpu().numpy()), pdf_sum_b)
    cmp_ds = compare_npe_vs_hbi_2d(hbi_results, list(s_ds_b.cpu().numpy()), pdf_ds_b)

    # Save concise metrics JSON (drop full rank lists to keep JSON compact)
    def _strip_ranks(d):
        return {k: v for k, v in d.items() if k != "ranks"}

    metrics_out = {
        "training": {
            "summary_nsf": {k: v for k, v in tr_sum_info.items() if k != "history"},
            "deepsets_nsf": {k: v for k, v in tr_ds_info.items() if k != "history"},
        },
        "xgb_point_metrics": xgb_metrics,
        "sbc_summary_nsf": _strip_ranks(sbc_sum),
        "sbc_deepsets_nsf": _strip_ranks(sbc_ds),
        "hbi_comparison_summary_nsf": cmp_sum,
        "hbi_comparison_deepsets_nsf": cmp_ds,
        "timing": timing,
        "bench_global_indices": bench_indices,
    }
    with open(out_dir / "stage_a_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    # 9. Generate all 4 Exp 2 (Stage A) figures
    plot_sbc_ranks(sbc_sum, sbc_ds, out_dir / "exp2_stage_a_sbc_ranks.png")
    plot_coverage_curves(sbc_sum, sbc_ds, out_dir / "exp2_stage_a_coverage.png")
    # Pick 4 interior + 2 boundary catalogs for the 6-panel overlay
    n_int = int(hcfg["n_benchmark_interior"])
    overlay_loc = [0, 1, 2, 3, n_int, n_int + 1]
    plot_hbi_overlays(
        hbi_results, pdf_sum_b, pdf_ds_b, bench_theta, overlay_loc, bench_indices,
        out_dir / "exp2_stage_a_hbi_overlay.png",
    )
    plot_hbi_agreement_and_summary(
        cmp_ds, cmp_sum, xgb_metrics, sbc_sum, sbc_ds, timing,
        out_dir / "exp2_stage_a_hbi_agreement.png",
    )

    print("[Phase 2] Summary:", flush=True)
    print(f"  Summary+NSF gate pass={sbc_sum['all_coverage_gates_pass']}, ELPD={sbc_sum['elpd_mean']:.3f}, W1_H0={cmp_sum['mean_w1_H0_sigma']:.3f}sig", flush=True)
    print(f"  DeepSets+NSF gate pass={sbc_ds['all_coverage_gates_pass']}, ELPD={sbc_ds['elpd_mean']:.3f}, W1_H0={cmp_ds['mean_w1_H0_sigma']:.3f}sig", flush=True)
    print(f"  Timing: HBI={timing['hbi_single_sec']:.2f}s vs DeepSets={timing['deepsets_5k_ms']:.1f}ms ({timing['hbi_single_sec']*1000/timing['deepsets_5k_ms']:.0f}x speedup)", flush=True)


if __name__ == "__main__":
    main()
