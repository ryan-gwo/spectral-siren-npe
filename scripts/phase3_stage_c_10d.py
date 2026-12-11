"""Phase 3 Step 2.3: Stage C (10D Full PL+P) MCMC HBI & Unified Exp 2 Cross-Stage Synthesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scripts.phase3_common import run_highd_stage_experiment


def plot_cross_stage_synthesis(
    sa_path: Path, sb_path: Path, sc_path: Path, out_path: Path
) -> None:
    with open(sa_path, "r", encoding="utf-8") as f:
        sa = json.load(f)
    with open(sb_path, "r", encoding="utf-8") as f:
        sb = json.load(f)
    with open(sc_path, "r", encoding="utf-8") as f:
        sc = json.load(f)

    stages = ["Stage A (2D)", "Stage B (4D)", "Stage C (10D)"]
    xp = np.arange(3)

    # Extract arrays for M1b, M2a, M2b
    w68_h0 = {
        "m1b": [
            sa["stage_a_phase2_ref"]["summary_nsf"]["H0_w68"],
            sb["sbc_summary_nsf"]["marginal_coverage"]["H0"]["width68_median"],
            sc["sbc_summary_nsf"]["marginal_coverage"]["H0"]["width68_median"],
        ],
        "m2a": [
            sa["stage_a_phase2_ref"]["deepsets_nsf"]["H0_w68"],
            sb["sbc_deepsets_nsf"]["marginal_coverage"]["H0"]["width68_median"],
            sc["sbc_deepsets_nsf"]["marginal_coverage"]["H0"]["width68_median"],
        ],
        "m2b": [
            sa["sbc_settransformer_nsf"]["marginal_coverage"]["H0"]["width68_median"],
            sb["sbc_settransformer_nsf"]["marginal_coverage"]["H0"]["width68_median"],
            sc["sbc_settransformer_nsf"]["marginal_coverage"]["H0"]["width68_median"],
        ],
    }

    kl_h0 = {
        "m1b": [
            sa["marginal_h0_kl"]["summary_nsf_mean_nats"],
            sb["sbc_summary_nsf"]["marginal_h0_kl_mean_nats"],
            sc["sbc_summary_nsf"]["marginal_h0_kl_mean_nats"],
        ],
        "m2a": [
            sa["marginal_h0_kl"]["deepsets_nsf_mean_nats"],
            sb["sbc_deepsets_nsf"]["marginal_h0_kl_mean_nats"],
            sc["sbc_deepsets_nsf"]["marginal_h0_kl_mean_nats"],
        ],
        "m2b": [
            sa["marginal_h0_kl"]["settransformer_nsf_mean_nats"],
            sb["sbc_settransformer_nsf"]["marginal_h0_kl_mean_nats"],
            sc["sbc_settransformer_nsf"]["marginal_h0_kl_mean_nats"],
        ],
    }

    elpd_gain_ds = [
        sa["stage_a_phase2_ref"]["deepsets_nsf"]["elpd"] - sa["stage_a_phase2_ref"]["summary_nsf"]["elpd"],
        sb["sbc_deepsets_nsf"]["elpd_mean"] - sb["sbc_summary_nsf"]["elpd_mean"],
        sc["sbc_deepsets_nsf"]["elpd_mean"] - sc["sbc_summary_nsf"]["elpd_mean"],
    ]
    elpd_gain_st = [
        sa["sbc_settransformer_nsf"]["elpd_mean"] - sa["stage_a_phase2_ref"]["summary_nsf"]["elpd"],
        sb["sbc_settransformer_nsf"]["elpd_mean"] - sb["sbc_summary_nsf"]["elpd_mean"],
        sc["sbc_settransformer_nsf"]["elpd_mean"] - sc["sbc_summary_nsf"]["elpd_mean"],
    ]

    w1_h0 = {
        "m1b": [
            sa["stage_a_phase2_ref"]["summary_nsf"]["w1_H0"],
            sb["hbi_comparison_summary_nsf"]["mean_w1_sigma"]["H0"],
            sc["hbi_comparison_summary_nsf"]["mean_w1_sigma"]["H0"],
        ],
        "m2a": [
            sa["stage_a_phase2_ref"]["deepsets_nsf"]["w1_H0"],
            sb["hbi_comparison_deepsets_nsf"]["mean_w1_sigma"]["H0"],
            sc["hbi_comparison_deepsets_nsf"]["mean_w1_sigma"]["H0"],
        ],
        "m2b": [
            sa["hbi_comparison_settransformer_nsf"]["mean_w1_H0_sigma"],
            sb["hbi_comparison_settransformer_nsf"]["mean_w1_sigma"]["H0"],
            sc["hbi_comparison_settransformer_nsf"]["mean_w1_sigma"]["H0"],
        ],
    }

    lat_ms = {
        "m0": [
            sa["stage_a_phase2_ref"]["hbi_single_sec"] * 1000.0,
            sb["timing"]["hbi_single_sec"] * 1000.0,
            sc["timing"]["hbi_single_sec"] * 1000.0,
        ],
        "m1b": [
            sa["stage_a_phase2_ref"]["summary_nsf"]["ms_5k"],
            sb["timing"]["summary_5k_ms"],
            sc["timing"]["summary_5k_ms"],
        ],
        "m2a": [
            sa["stage_a_phase2_ref"]["deepsets_nsf"]["ms_5k"],
            sb["timing"]["deepsets_5k_ms"],
            sc["timing"]["deepsets_5k_ms"],
        ],
        "m2b": [
            sa["settransformer_5k_ms"],
            sb["timing"]["settransformer_5k_ms"],
            sc["timing"]["settransformer_5k_ms"],
        ],
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    bw = 0.24

    # 1. H0 68% CI Width
    ax = axes[0, 0]
    for (k, lbl, col), off in zip(
        [("m1b", "M1b (Summary+NSF)", "#ff7f0e"), ("m2a", "M2a (DeepSets+NSF)", "#1f77b4"), ("m2b", "M2b (SetTrans.+NSF)", "#2ca02c")],
        [-bw, 0.0, bw],
    ):
        ax.bar(xp + off, w68_h0[k], bw * 0.92, color=col, alpha=0.88, label=lbl)
        for xi, yv in zip(xp + off, w68_h0[k]):
            ax.text(xi, yv + 0.4, f"{yv:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(stages)
    ax.set_ylabel(r"Median $H_0$ 68% CI Width [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]")
    ax.set_ylim(0, max(w68_h0["m1b"] + w68_h0["m2a"] + w68_h0["m2b"]) * 1.24)
    ax.set_title(r"$H_0$ Credible Width Degradation Under Nuisance Marginalization")
    ax.legend(fontsize=8.2)

    # 2. Marginal H0 KL Info Gain
    ax = axes[0, 1]
    for (k, lbl, col), off in zip(
        [("m1b", "M1b (Summary+NSF)", "#ff7f0e"), ("m2a", "M2a (DeepSets+NSF)", "#1f77b4"), ("m2b", "M2b (SetTrans.+NSF)", "#2ca02c")],
        [-bw, 0.0, bw],
    ):
        ax.bar(xp + off, kl_h0[k], bw * 0.92, color=col, alpha=0.88, label=lbl)
        for xi, yv in zip(xp + off, kl_h0[k]):
            ax.text(xi, yv + 0.015, f"{yv:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(stages)
    ax.set_ylabel(r"Marginal $D_{\mathrm{KL}}(q(H_0|\mathcal{D}) \,\|\, \mathcal{U}(40,120))$ [nats]")
    ax.set_ylim(0, max(kl_h0["m1b"] + kl_h0["m2a"] + kl_h0["m2b"]) * 1.24)
    ax.set_title(r"Cosmological $H_0$ Information Gain (M1b vs. M2a vs. M2b)")
    ax.legend(fontsize=8.2)

    # 3. vs HBI W1(H0) & Joint ELPD Gain
    ax = axes[1, 0]
    ax2 = ax.twinx()
    for (k, lbl, col), off in zip(
        [("m1b", "M1b W1(H0)", "#ff7f0e"), ("m2a", "M2a W1(H0)", "#1f77b4"), ("m2b", "M2b W1(H0)", "#2ca02c")],
        [-bw, 0.0, bw],
    ):
        ax.bar(xp + off, w1_h0[k], bw * 0.92, color=col, alpha=0.72, label=lbl)
    ax2.plot(xp, elpd_gain_ds, "o--", color="#08306b", lw=2.0, ms=6.0, label=r"$\Delta$ELPD (M2a - M1b)")
    ax2.plot(xp, elpd_gain_st, "^:", color="#00441b", lw=2.0, ms=6.0, label=r"$\Delta$ELPD (M2b - M1b)")
    ax.set_xticks(xp)
    ax.set_xticklabels(stages)
    ax.set_ylabel(r"Mean $W_1(H_0) / \sigma_{\mathrm{HBI}}$ (Lower Better)")
    ax2.set_ylabel(r"Joint ELPD Gain over Summary+NSF [nats] (Higher Better)")
    ax.set_title("HBI Posterior Fidelity & Joint Log-Posterior Advantage")
    all_w1 = w1_h0["m1b"] + w1_h0["m2a"] + w1_h0["m2b"]
    ax.set_ylim(0, max(all_w1) * 1.38)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6)

    # 4. Log-scale Runtime Speedup
    ax = axes[1, 1]
    for k, lbl, col, mk in [
        ("m0", "Model 0: Exact HBI (Grid / MCMC)", "black", "D"),
        ("m1b", "Model 1b: Summary + NSF (5k draws)", "#ff7f0e", "s"),
        ("m2a", "Model 2a: DeepSets + NSF (5k draws)", "#1f77b4", "o"),
        ("m2b", "Model 2b: SetTransformer + NSF (5k draws)", "#2ca02c", "^"),
    ]:
        ax.semilogy(xp, lat_ms[k], f"{mk}-", color=col, lw=2.0, ms=6.5, label=lbl)
    for xi in range(3):
        sp = lat_ms["m0"][xi] / lat_ms["m2a"][xi]
        ax.annotate(
            f"{sp:.0f}x faster",
            xy=(xi, lat_ms["m2a"][xi]),
            xytext=(xi, lat_ms["m0"][xi] ** 0.52 * lat_ms["m2a"][xi] ** 0.48),
            ha="center",
            arrowprops=dict(arrowstyle="->", color="gray", lw=0.9),
            fontsize=8.2,
            color="#1f77b4",
            weight="bold",
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Single-Catalog Posterior Latency [ms] (Log Scale)")
    ax.set_ylim(10.0, max(lat_ms["m0"]) * 3.0)
    ax.set_title("Single-Catalog Inference Scaling Across Parameter Dimensionality")
    ax.legend(fontsize=8.0, loc="center left")

    fig.suptitle("Exp 2 Synthesis: Progressive 2D -> 4D -> 10D Representation & HBI Benchmark (N=150)", y=1.01, fontsize=12.6)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Stage C (10D) Exp 2 Runner")
    parser.add_argument("--no-reuse", action="store_true", help="Retrain models even if checkpoints exist.")
    parser.add_argument(
        "--config",
        default="configs/phase3_exp2_exp3.yaml",
        help="YAML configuration path for the Stage C run.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = run_highd_stage_experiment(
        stage_name="stage_c",
        stage_label="Stage C (10D)",
        cfg=cfg,
        corner_param_names=("H0", "mu_m", "alpha", "kappa", "m_max"),
        reuse_checkpoints=not args.no_reuse,
    )
    for key in ("summary_nsf", "deepsets_nsf", "settransformer_nsf"):
        sd = res[f"sbc_{key}"]
        cd = res[f"hbi_comparison_{key}"]
        print(
            f"[Stage C Summary] {key}: cov={sd['coverage_pass_count']}/{sd['coverage_total_checks']}, "
            f"h0_tarp={sd['h0_and_tarp_gates_pass']}, ELPD={sd['elpd_mean']:.3f}, "
            f"H0_w68={sd['marginal_coverage']['H0']['width68_median']:.2f}, "
            f"margH0_KL={sd['marginal_h0_kl_mean_nats']:.3f}, W1_H0={cd['mean_w1_sigma']['H0']:.3f}sig",
            flush=True,
        )

    out_dir = Path(cfg["paths"]["output_dir"])
    sa_p = out_dir / "stage_a_settransformer_metrics.json"
    sb_p = out_dir / "stage_b_metrics.json"
    sc_p = out_dir / "stage_c_metrics.json"
    if sa_p.exists() and sb_p.exists() and sc_p.exists():
        plot_cross_stage_synthesis(sa_p, sb_p, sc_p, out_dir / "exp2_cross_stage_summary.png")
        print("[Stage C] Generated exp2_cross_stage_summary.png", flush=True)


if __name__ == "__main__":
    main()
