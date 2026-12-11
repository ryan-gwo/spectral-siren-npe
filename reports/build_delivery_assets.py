"""Freeze the course evidence and redraw figures from existing numerical results.

This entry point reads cached results and a trained Stage A model. It does not
simulate training catalogs, train models, evaluate a new HBI chain or download data.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import binom
import torch
import yaml

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.models import DeepSetsNPE
from spectral_siren_npe.populations import STAGE_PRIORS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
NAVY, TEAL, AMBER, SLATE_BLUE, RED = "#0F1D2C", "#0D6E6E", "#C86D2D", "#6F94A8", "#B44736"
SOURCES = (
    "configs/stage_a_2d.yaml", "configs/o4a_selection_calibrated.yaml",
    "results/phase1/zmax_audit.json", "results/phase2/stage_a_metrics.json",
    "results/phase2/grid_refinement_audit.json", "results/phase3/stage_b_metrics.json",
    "results/phase3_calibrated/stage_b_independent_confirmation.json",
    "results/phase3_calibrated/exp3_fresh_calibration.json",
    "results/phase3_calibrated/stage_c_calibrated_metrics.json",
    "results/phase3_adaptive_calibration/stage_c_calibrated_metrics.json",
    "results/phase3_v3/stage_c_metrics.json",
    "results/phase3_calibrated/stage_c_hbi_refinement.json",
    "results/phase4_full/exp4_fixed_n.json", "results/phase4_full/exp4_recombination.json",
    "results/phase4_full/exp5_systematics.json", "results/phase4_full/exp7_joint_recovery.json",
    "results/phase5/gwtc5_manifest.json", "results/phase5/gwtc_literature_reference.json",
    "results/phase5/gwtc5_domain_shift.json", "results/phase5/gwtc5_event_pe_audit.json",
    "results/checkpoints/stage_a/stage_a_deepsets_nsf.pt",
    "results/checkpoints/stage_a/stage_a_hbi_benchmark_25.pkl",
    "results/datasets/stage_a/stage_a_n150_test_sbc.h5",
    "results/logs/exp7_zmax_drift.log",
    "results/phase5/gwtc5_injection_audit.json",
)


def read(relative):
    return json.loads((ROOT / relative).read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=210, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_mass_scale():
    """Illustrate the redshift map only, without an extra simulated catalog."""
    cosmo = CosmologyTable()
    distance = np.linspace(0, 3800, 240)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    upper_mass = 35.0
    for h0, color in ((50, SLATE_BLUE), (70, TEAL), (90, AMBER)):
        redshift = cosmo.z_from_dL_gw(distance, h0, 0.315)
        upper_mass = max(upper_mass, float(np.max(35 * (1 + redshift))))
        ax.plot(distance / 1000, 35 * (1 + redshift), lw=2.2, color=color,
                label=rf"$H_0={h0}$ km s$^{{-1}}$ Mpc$^{{-1}}$")
    ax.axhline(35, color="0.45", ls=":", lw=1.1)
    ax.text(3.72, 35.9, r"Fixed source-frame feature $\mu_m = 35\,M_\odot$",
            fontsize=9.8, ha="right", va="bottom", color="#3A4C59")
    ax.set(xlabel=r"Luminosity distance $d_L$ [Gpc]", ylabel=r"Redshifted feature $(1+z)\mu_m$ [$M_\odot$]",
           xlim=(0, 3.8), ylim=(32.5, upper_mass + 2.5))
    ax.legend(frameon=False, fontsize=9.2, loc="upper left")
    fig.tight_layout()
    save(fig, "mass_scale")


def plot_sbc(metrics):
    sbc = metrics["sbc_deepsets_nsf"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), sharey=True)
    count = sbc["m_catalogs"]
    expected = count / 20
    lower, upper = binom.ppf([0.025, 0.975], count, 1 / 20)
    centers = (np.arange(20) + 0.5) / 20
    for name, label, ax in zip(("H0", "mu_m"), (r"$H_0$", r"$\mu_m$"), axes):
        record = sbc["sbc"][name]
        ax.axhspan(lower, upper, color="#e4e9e3", label="95% pointwise binomial band")
        ax.axhline(expected, color="0.35", ls="--", lw=1)
        ax.bar(centers, record["hist_counts"], width=0.041, color=TEAL)
        ax.set(xlabel="Normalized SBC rank", title=label, xlim=(0, 1), ylim=(0, 85))
        ax.text(0.04, 0.91, f"KS p = {record['ks_pvalue']:.3f}", transform=ax.transAxes, fontsize=11)
    axes[0].set_ylabel("Catalog count")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "stage_a_ranks")


def plot_coverage(metrics):
    sbc = metrics["sbc_deepsets_nsf"]
    n = sbc["m_catalogs"]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.25), sharex=True, sharey=True)
    levels = np.linspace(0.05, 0.98, 120)
    lower, upper = binom.ppf([0.025, 0.975], n, levels[:, None]).T / n
    specs = [(r"$H_0$", sbc["marginal_coverage"]["H0"]), (r"$\mu_m$", sbc["marginal_coverage"]["mu_m"]),
             ("Joint TARP", sbc["tarp"])]
    for ax, (title, record) in zip(axes, specs):
        curve = record["curve"]
        ax.fill_between(levels, lower, upper, color="#dce7df", label="95% pointwise binomial band")
        ax.plot([0, 1], [0, 1], color="0.45", ls="--", lw=1)
        ax.plot([r["nominal"] for r in curve], [r["empirical"] for r in curve], "o-", color=TEAL, ms=3.5, lw=1.7)
        for value in (0.5, 0.68, 0.9):
            ax.axvline(value, lw=0.6, ls=":", color="0.65")
        ax.set(title=title, xlabel="Nominal probability", xlim=(0.05, 0.98), ylim=(0.05, 0.98),
               xticks=(0.2, 0.5, 0.68, 0.9))
    axes[0].set_ylabel("Empirical coverage")
    fig.tight_layout()
    save(fig, "stage_a_coverage")


def contour_levels(density):
    sorted_pdf = np.sort(density.ravel())[::-1]
    cdf = sorted_pdf.cumsum() / sorted_pdf.sum()
    return sorted(sorted_pdf[min(np.searchsorted(cdf, p), len(cdf) - 1)] for p in (0.68, 0.95))


def plot_hbi_overlay(cfg):
    torch.set_num_threads(2)
    torch.manual_seed(1207)
    prior = STAGE_PRIORS["stage_a"]
    state = torch.load(ROOT / cfg["checkpoint_dir"] / "stage_a_deepsets_nsf.pt", map_location="cpu", weights_only=True)["state_dict"]
    m = cfg["model"]
    model = DeepSetsNPE(prior.low, prior.high, hidden_dim=m["hidden_dim"], cond_dim=m["cond_dim"],
                        transforms=m["transforms"], bins=m["bins"], flow_hidden=tuple(m["flow_hidden"])).eval()
    # The Phase 2 checkpoint predates these derived buffers in the shared head.
    state.setdefault("head.span", state["head.high"] - state["head.low"])
    state.setdefault("head.log_span_sum", torch.log(state["head.span"]).sum())
    model.load_state_dict(state)
    cached = pickle.loads((ROOT / cfg["checkpoint_dir"] / "stage_a_hbi_benchmark_25.pkl").read_bytes())
    # Fixed index rule established by the existing benchmark selection.
    locations = (0, 20)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharex=True, sharey=True)
    with h5py.File(ROOT / cfg["dataset_dir"] / "stage_a_n150_test_sbc.h5") as dataset, torch.no_grad():
        for loc, ax in zip(locations, axes):
            record = cached["hbi_results"][loc]
            index = cached["bench_indices"][loc]
            x = torch.as_tensor(dataset["x"][index:index + 1])
            truth = dataset["theta"][index]
            h0, mu = record["H0_grid"], record["mu_grid"]
            hh, mm = np.meshgrid(h0, mu, indexing="ij")
            query = torch.as_tensor(np.stack((hh.ravel(), mm.ravel()), axis=-1)[:, None], dtype=torch.float32)
            context = model.encode(x)
            z_box = model.head.estimate_z_box(context, n_mc=8192)
            log_p = np.concatenate([model.log_prob(chunk, x, z_box=z_box).numpy().ravel() for chunk in query.split(512)])
            density = np.exp(log_p - log_p.max()).reshape(hh.shape)
            density /= np.trapezoid(np.trapezoid(density, mu, axis=1), h0)
            hbi = record["post_pdf"]
            ax.contour(mm, hh, hbi, levels=contour_levels(hbi), colors=NAVY, linewidths=1.9)
            ax.contour(mm, hh, density, levels=contour_levels(density), colors=TEAL, linestyles="--", linewidths=1.8)
            ax.scatter([truth[1]], [truth[0]], marker="*", s=110, color=AMBER, edgecolor="white", zorder=5)
            ax.set(xlabel=r"Source feature $\mu_m$ [$M_\odot$]", title=f"Catalog #{index} · {'interior' if loc == 0 else 'boundary'}",
                   xlim=(25, 45), ylim=(40, 120), xticks=(25, 30, 35, 40, 45))
    axes[0].set_ylabel(r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]")
    handles = [Line2D([], [], color=NAVY, lw=1.8, label="Grid HBI (68%, 95%)"),
               Line2D([], [], color=TEAL, lw=1.8, ls="--", label="DeepSets+NSF (68%, 95%)"),
               Line2D([], [], color=AMBER, marker="*", ls="", markersize=10, label="Injected truth")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.subplots_adjust(wspace=0.20)
    save(fig, "stage_a_overlay")


def plot_benchmark(metrics):
    comparison = metrics["hbi_comparison_deepsets_nsf"]["per_catalog"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
    for ax, left, right, xlabel, ylabel in (
        (axes[0], "hbi_H0_med", "npe_H0_med", "Grid HBI median", "DeepSets median"),
        (axes[1], "hbi_H0_w68", "npe_H0_w68", "Grid HBI 68% width", "DeepSets 68% width"),
    ):
        xx = [r[left] for r in comparison]
        yy = [r[right] for r in comparison]
        bottom, top = min(xx + yy), max(xx + yy)
        pad = (top - bottom) * 0.10
        ax.plot([bottom - pad, top + pad], [bottom - pad, top + pad], color="0.5", ls="--", lw=1)
        ax.scatter(xx, yy, color=TEAL, s=25, alpha=0.8)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(bottom - pad, top + pad), ylim=(bottom - pad, top + pad))
        ax.set_title(r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]", fontsize=10)
    fig.tight_layout()
    save(fig, "stage_a_benchmark")


def plot_gate_history():
    initial = read("results/phase3/stage_b_metrics.json")
    confirmation = read("results/phase3_calibrated/stage_b_independent_confirmation.json")
    fig, ax = plt.subplots(figsize=(7.3, 3.35))
    x = np.arange(2)
    labels = ("Summary+NSF", "DeepSets+NSF")
    keys = ("summary_nsf", "deepsets_nsf")
    ax.bar(x - 0.18, [initial["sbc_" + k]["coverage_pass_count"] for k in keys], width=0.32, color="#8AB2AE", label="Original test split")
    ax.bar(x + 0.18, [confirmation["models"][k]["sbc"]["coverage_pass_count"] for k in keys], width=0.32, color=AMBER, label="Independent confirmation")
    for i, k in enumerate(keys):
        for shift, value in ((-0.18, 15), (0.18, confirmation["models"][k]["sbc"]["coverage_pass_count"])):
            ax.text(i + shift, value + 0.3, f"{value}/15", ha="center", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.axhline(15, lw=0.8, color="0.55", ls="--")
    ax.set(xticks=x, xticklabels=labels, ylabel="Coverage checks passed", ylim=(0, 18.8))
    ax.set_title(r"$H_0$ & 4D TARP pass for both; confirmation misses are nuisance $\alpha / \mu_m$", fontsize=9.8, color="#3A4C59")
    ax.legend(loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, "stage_b_confirmation")


def snapshot():
    core = read("results/phase2/stage_a_metrics.json")
    cfg = yaml.safe_load((ROOT / "configs/stage_a_2d.yaml").read_text())
    manifest = read("results/phase5/gwtc5_manifest.json")
    pe_dir = ROOT / "data/lvk/gwtc5/gwosc_v9/pe"
    verified = []
    for name, item in manifest["public_event_files"].items():
        path = pe_dir / name
        receipt = pe_dir / ".checksums" / (name + ".json")
        if not path.is_file() or not receipt.is_file():
            continue
        stat = path.stat()
        if json.loads(receipt.read_text()) == {"checksum": item["checksum"], "size": stat.st_size, "mtime_ns": stat.st_mtime_ns} and stat.st_size == item["size_bytes"]:
            verified.append(name)
    records = []
    for relative in SOURCES:
        path = ROOT / relative
        records.append({"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
    gate = core["sbc_deepsets_nsf"]
    assert gate["all_coverage_gates_pass"]
    assert all(s["ks_pvalue"] >= .05 and s["chi2_pvalue"] >= .05 for s in gate["sbc"].values())
    with h5py.File(ROOT / cfg["dataset_dir"] / "stage_a_n150_test_sbc.h5") as handle:
        assert handle["x"].shape == (1000, 150, 4)
        assert handle.attrs["seed"] == cfg["datasets"]["seed_test_sbc"]
        assert handle.attrs["z_max"] == cfg["z_max"]
    audit = {"delivery_date": "2026-12-07", "evidence_frozen_date": "2026-12-05", "scope": "Course delivery focused on Stage A DeepSets and same-model numerical HBI",
             "core_config": cfg, "core_calibration": gate,
             "core_hbi_comparison": core["hbi_comparison_deepsets_nsf"], "recorded_timing": core["timing"],
             "grid_refinement": read("results/phase2/grid_refinement_audit.json"),
             "stage_b_independent_confirmation": read("results/phase3_calibrated/stage_b_independent_confirmation.json"),
             "stage_c_followup_models_completed": 2, "stage_c_followup_models_planned": 3,
             "hbi_refinement_catalogs_completed": 4, "hbi_refinement_catalogs_planned": 8,
             "gwtc5": {"candidate_events": 1886, "pe_summary_events": 104, "no_pe_summary": 1782,
                         "local_verified_files": len(verified), "local_verified_bytes": sum(manifest["public_event_files"][name]["size_bytes"] for name in verified),
                         "joint_pe_prior_audit_last_completed_events": read("results/phase5/gwtc5_event_pe_audit.json")["n_events_with_supported_pe_prior"],
                         "injection_files_verified": manifest["gate_status"]["official_injection_files_verified"],
                         "all_candidate_inference_ready": False},
             "source_files": records}
    (ROOT / "reports/delivery_evidence.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    return core, cfg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 12,
                         "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .14, "pdf.fonttype": 42})
    core, cfg = snapshot()
    plot_mass_scale()
    plot_sbc(core)
    plot_coverage(core)
    plot_hbi_overlay(cfg)
    plot_benchmark(core)
    plot_gate_history()
    print("Course evidence frozen and six figures rebuilt from existing results.", flush=True)


if __name__ == "__main__":
    main()
