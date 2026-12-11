"""Phase 3 Step 2.1: Complete Stage A (2D) 4-Model Comparison (add Model 2b Set Transformer)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom
import torch
import yaml

from spectral_siren_npe.baselines import SummaryFlowNPE
from spectral_siren_npe.calibration import (
    binomial_ci_clopper_pearson,
    compare_npe_vs_hbi_2d,
    marginal_h0_kl_info_gain,
    run_sbc_and_coverage,
)
from spectral_siren_npe.models import DeepSetsNPE, SetTransformerNPE
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.train import NPETrainConfig, train_npe_model
from scripts.phase3_common import (
    benchmark_5k_latency_ms,
    compute_posterior_median_rmse,
    plot_coverage_grid,
    strip_ranks,
    wrap_npe_callables,
)


def evaluate_npe_on_grid_2d(
    model, inputs_batch: np.ndarray, H0_grid: np.ndarray, mu_grid: np.ndarray, batch_size: int = 5
):
    HH, MM = np.meshgrid(H0_grid, mu_grid, indexing="ij")
    pts = np.stack([HH.ravel(), MM.ravel()], axis=-1).astype(np.float32)
    B = inputs_batch.shape[0]
    pts_base = torch.from_numpy(pts)[:, None, :]
    model = model.cpu()
    model.eval()
    pdfs = []
    with torch.no_grad():
        for st in range(0, B, batch_size):
            ed = min(st + batch_size, B)
            sub_B = ed - st
            x_t = torch.as_tensor(inputs_batch[st:ed], dtype=torch.float32)
            pts_t = pts_base.expand(-1, sub_B, -1)
            lp = model.log_prob(pts_t, x_t, n_z_mc=4096).cpu().numpy()
            for b in range(sub_B):
                raw = np.where(np.isfinite(lp[:, b]), np.exp(lp[:, b] - np.max(lp[:, b])), 0.0)
                grid = raw.reshape(H0_grid.size, mu_grid.size)
                norm = float(np.trapezoid(np.trapezoid(grid, mu_grid, axis=1), H0_grid))
                pdfs.append(grid / max(norm, 1e-300))
    return pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Stage A SetTransformer Comparison")
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()

    with open("configs/phase3_exp2_exp3.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p_cfg = cfg["paths"]
    out_dir = Path(p_cfg["output_dir"])
    ckpt_dir = Path(p_cfg["checkpoint_dir"])
    sa_ds_dir = Path(p_cfg["stage_a_dataset_dir"])
    sa_ckpt_dir = Path(p_cfg["stage_a_checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    prior = STAGE_PRIORS["stage_a"]
    with h5py.File(sa_ds_dir / "stage_a_n150_train.h5", "r") as f:
        train_theta, train_x = f["theta"][:], f["x"][:]
    with h5py.File(sa_ds_dir / "stage_a_n150_val.h5", "r") as f:
        val_theta, val_x = f["theta"][:], f["x"][:]
    with h5py.File(sa_ds_dir / "stage_a_n150_test_sbc.h5", "r") as f:
        test_theta, test_x = f["theta"][:], f["x"][:]

    with open(p_cfg["stage_a_metrics_json"], "r", encoding="utf-8") as f:
        sa_metrics = json.load(f)

    import pickle
    with open(sa_ckpt_dir / "stage_a_hbi_benchmark_25.pkl", "rb") as f:
        hbi_cache = pickle.load(f)
    hbi_results = hbi_cache["hbi_results"]
    bench_indices = hbi_cache["bench_indices"]

    # Train Model 2b: SetTransformerNPE on Stage A
    st_cfg = cfg["stage_a_settransformer"]
    mcfg = st_cfg["model"]
    tcfg_raw = st_cfg["training"]

    x_mean = train_x.mean(axis=(0, 1))
    x_std = train_x.std(axis=(0, 1))
    model_st = SetTransformerNPE(
        low=prior.low,
        high=prior.high,
        in_dim=4,
        d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg["n_heads"]),
        n_inducing=int(mcfg["n_inducing"]),
        n_seeds=int(mcfg["n_seeds"]),
        n_isab=int(mcfg["n_isab"]),
        cond_dim=int(mcfg["cond_dim"]),
        dropout=float(mcfg["dropout"]),
        transforms=int(mcfg["transforms"]),
        bins=int(mcfg["bins"]),
        flow_hidden=tuple(int(v) for v in mcfg["flow_hidden"]),
        x_mean=x_mean,
        x_std=x_std,
        transform_mode=str(mcfg["transform_mode"]),
    )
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
        seed=int(st_cfg["seed"]),
    )
    st_ckpt = ckpt_dir / "stage_a_settransformer_nsf.pt"
    if (not args.no_reuse) and st_ckpt.exists():
        print(f"[Stage A M2b] Reusing checkpoint {st_ckpt.name}...", flush=True)
        obj = torch.load(st_ckpt, map_location="cpu", weights_only=False)
        model_st.load_state_dict(obj["state_dict"])
        tr_st_info = {
            "best_epoch": int(obj["best_epoch"]),
            "best_val_loss": float(obj["best_val_loss"]),
            "elapsed_sec": float(obj["elapsed_sec"]),
            "n_params": int(sum(p.numel() for p in model_st.parameters())),
        }
    else:
        print("[Stage A M2b] Training SetTransformerNPE...", flush=True)
        tr_st_info = train_npe_model(
            model_st, train_x, train_theta, val_x, val_theta, tcfg, st_ckpt, permute_events=True
        )

    print("[Stage A M2b] Running M=1,000 SBC & Coverage...", flush=True)
    s_fn, lp_fn = wrap_npe_callables(model_st)
    sbc_st = run_sbc_and_coverage(
        s_fn, lp_fn, test_x, test_theta, prior.free_names, prior.low, prior.high,
        n_post_samples=1000, seed=int(st_cfg["sbc_seed"]),
    )
    sbc_st["point_rmse"] = compute_posterior_median_rmse(
        model_st, test_x, test_theta, prior.free_names
    )
    st_5k_ms = benchmark_5k_latency_ms(model_st, test_x[0])

    # Load Stage A Summary & DeepSets checkpoints to also compute marginal_h0_kl consistently
    ds_ckpt = torch.load(sa_ckpt_dir / "stage_a_deepsets_nsf.pt", map_location="cpu", weights_only=False)
    model_ds = DeepSetsNPE(
        low=prior.low, high=prior.high, in_dim=4,
        hidden_dim=128, cond_dim=128, transforms=5, bins=8, flow_hidden=(128, 128),
        x_mean=x_mean, x_std=x_std, transform_mode="linear",
    )
    model_ds.load_state_dict(ds_ckpt["state_dict"], strict=False)
    ds_sfn, _ = wrap_npe_callables(model_ds)
    ds_h0_samps = np.concatenate([ds_sfn(test_x[i:i+64], 1000)[0][:, :, 0] for i in range(0, len(test_x), 64)], axis=0)
    ds_h0_kl = marginal_h0_kl_info_gain(ds_h0_samps, 40.0, 120.0)

    from spectral_siren_npe.features import FeatureStandardizer, extract_catalog_features
    train_feat = extract_catalog_features(train_x)
    test_feat = extract_catalog_features(test_x)
    fstd = FeatureStandardizer().fit(train_feat)
    sum_ckpt = torch.load(sa_ckpt_dir / "stage_a_summary_nsf.pt", map_location="cpu", weights_only=False)
    model_sum = SummaryFlowNPE(
        feat_dim=train_feat.shape[1], low=prior.low, high=prior.high,
        hidden_dim=128, cond_dim=128, transforms=5, bins=8, flow_hidden=(128, 128),
        feat_mean=fstd.mean, feat_std=fstd.std, dropout=0.15, transform_mode="linear",
    )
    model_sum.load_state_dict(sum_ckpt["state_dict"], strict=False)
    sum_sfn, _ = wrap_npe_callables(model_sum)
    sum_h0_samps = np.concatenate([sum_sfn(test_feat[i:i+64], 1000)[0][:, :, 0] for i in range(0, len(test_feat), 64)], axis=0)
    sum_h0_kl = marginal_h0_kl_info_gain(sum_h0_samps, 40.0, 120.0)

    # 25-catalog HBI comparison for M2b
    bench_x = test_x[bench_indices]
    model_st = model_st.cpu()
    model_st.eval()
    with torch.no_grad():
        s_st_b, _ = model_st.sample_posterior(torch.as_tensor(bench_x, dtype=torch.float32), n_samples=4000)
    pdf_st_b = evaluate_npe_on_grid_2d(model_st, bench_x, hbi_results[0]["H0_grid"], hbi_results[0]["mu_grid"])
    cmp_st = compare_npe_vs_hbi_2d(hbi_results, list(s_st_b.cpu().numpy()), pdf_st_b)

    out_payload = {
        "training_settransformer": {k: v for k, v in tr_st_info.items() if k != "history"},
        "sbc_settransformer_nsf": strip_ranks(sbc_st),
        "hbi_comparison_settransformer_nsf": cmp_st,
        "settransformer_5k_ms": st_5k_ms,
        "marginal_h0_kl": {
            "summary_nsf_mean_nats": float(np.mean(sum_h0_kl)),
            "summary_nsf_se_nats": float(np.std(sum_h0_kl, ddof=1) / np.sqrt(len(sum_h0_kl))),
            "deepsets_nsf_mean_nats": float(np.mean(ds_h0_kl)),
            "deepsets_nsf_se_nats": float(np.std(ds_h0_kl, ddof=1) / np.sqrt(len(ds_h0_kl))),
            "settransformer_nsf_mean_nats": float(sbc_st["marginal_h0_kl_mean_nats"]),
            "settransformer_nsf_se_nats": float(sbc_st["marginal_h0_kl_se_nats"]),
        },
        "stage_a_phase2_ref": {
            "summary_nsf": {
                "all_pass": sa_metrics["sbc_summary_nsf"]["all_coverage_gates_pass"],
                "H0_w68": sa_metrics["sbc_summary_nsf"]["marginal_coverage"]["H0"]["width68_median"],
                "mu_w68": sa_metrics["sbc_summary_nsf"]["marginal_coverage"]["mu_m"]["width68_median"],
                "elpd": sa_metrics["sbc_summary_nsf"]["elpd_mean"],
                "kl": sa_metrics["sbc_summary_nsf"]["kl_info_gain_mean_nats"],
                "H0_rmse": sa_metrics["sbc_summary_nsf"]["point_rmse"]["H0"],
                "w1_H0": sa_metrics["hbi_comparison_summary_nsf"]["mean_w1_H0_sigma"],
                "jsd_2d": sa_metrics["hbi_comparison_summary_nsf"]["mean_jsd_2d_nats"],
                "ms_5k": sa_metrics["timing"]["summary_5k_ms"],
            },
            "deepsets_nsf": {
                "all_pass": sa_metrics["sbc_deepsets_nsf"]["all_coverage_gates_pass"],
                "H0_w68": sa_metrics["sbc_deepsets_nsf"]["marginal_coverage"]["H0"]["width68_median"],
                "mu_w68": sa_metrics["sbc_deepsets_nsf"]["marginal_coverage"]["mu_m"]["width68_median"],
                "elpd": sa_metrics["sbc_deepsets_nsf"]["elpd_mean"],
                "kl": sa_metrics["sbc_deepsets_nsf"]["kl_info_gain_mean_nats"],
                "H0_rmse": sa_metrics["sbc_deepsets_nsf"]["point_rmse"]["H0"],
                "w1_H0": sa_metrics["hbi_comparison_deepsets_nsf"]["mean_w1_H0_sigma"],
                "jsd_2d": sa_metrics["hbi_comparison_deepsets_nsf"]["mean_jsd_2d_nats"],
                "ms_5k": sa_metrics["timing"]["deepsets_5k_ms"],
            },
            "xgb": sa_metrics["xgb_point_metrics"],
            "hbi_single_sec": sa_metrics["timing"]["hbi_single_sec"],
        },
    }
    with open(out_dir / "stage_a_settransformer_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    # Combined 4-panel figure: SBC ranks (H0 & mu_m) for SetTransformer, Coverage comparison, & Table
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), gridspec_kw={"width_ratios": [1.0, 1.25]})
    m_cat = sbc_st["m_catalogs"]
    n_bins = 20
    lo_95, hi_95 = binom.ppf([0.025, 0.975], m_cat, 1.0 / n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.86

    # Top-left: M2b SBC ranks H0 & mu_m overlaid / side-by-side offset bars
    ax = axes[0, 0]
    ax.axhspan(lo_95, hi_95, color="gray", alpha=0.22, label="95% Binomial Band")
    ax.axhline(m_cat / n_bins, color="k", ls="--", lw=1.0, label="Uniform")
    c_h0 = np.asarray(sbc_st["sbc"]["H0"]["hist_counts"], dtype=float)
    c_mu = np.asarray(sbc_st["sbc"]["mu_m"]["hist_counts"], dtype=float)
    ax.bar(centers - width * 0.22, c_h0, width=width * 0.44, color="#2ca02c", alpha=0.82,
           label=rf"$H_0$ (KS p={sbc_st['sbc']['H0']['ks_pvalue']:.2f})")
    ax.bar(centers + width * 0.22, c_mu, width=width * 0.44, color="#17becf", alpha=0.75,
           label=rf"$\mu_m$ (KS p={sbc_st['sbc']['mu_m']['ks_pvalue']:.2f})")
    ax.set_xlabel("Normalized SBC Rank")
    ax.set_ylabel(f"Count (M={m_cat})")
    ax.set_title("Model 2b (SetTransformer+NSF) Stage A SBC Ranks")
    ax.set_ylim(0, max(hi_95 * 1.35, float(max(np.max(c_h0), np.max(c_mu))) * 1.18))
    ax.legend(fontsize=8.2)

    # Top-right: 2D Joint TARP coverage across M1b, M2a, M2b
    ax = axes[0, 1]
    nom_g = np.linspace(0.05, 0.98, 60)
    ci_l = [binomial_ci_clopper_pearson(int(round(p * m_cat)), m_cat)[0] * 100.0 for p in nom_g]
    ci_h = [binomial_ci_clopper_pearson(int(round(p * m_cat)), m_cat)[1] * 100.0 for p in nom_g]
    ax.fill_between(nom_g * 100.0, ci_l, ci_h, color="gray", alpha=0.22, label="95% Clopper-Pearson")
    ax.plot([0, 100], [0, 100], "k--", lw=1.1, label="Ideal")
    for lbl, sd, col, mk in [
        ("Model 1b (Summary+NSF)", sa_metrics["sbc_summary_nsf"], "#ff7f0e", "s"),
        ("Model 2a (DeepSets+NSF)", sa_metrics["sbc_deepsets_nsf"], "#1f77b4", "o"),
        ("Model 2b (SetTransformer+NSF)", sbc_st, "#2ca02c", "^"),
    ]:
        cv = sd["tarp"]["curve"]
        ax.plot([c["nominal"] * 100.0 for c in cv], [c["empirical"] * 100.0 for c in cv],
                f"{mk}-", color=col, lw=1.6, ms=4.2, label=lbl)
    ax.set_xlim(5, 98); ax.set_ylim(5, 98)
    ax.set_xlabel("Nominal Credible Level [%]")
    ax.set_ylabel("Empirical 2D TARP Coverage [%]")
    ax.set_title("Stage A Joint TARP Calibration (M1b vs M2a vs M2b)")
    ax.legend(loc="upper left", fontsize=8.2)

    # Bottom-left: H0 & mu_m vs Grid HBI W1 [sigma] bar comparison
    ax = axes[1, 0]
    models_x = ["Model 1b\n(Summary)", "Model 2a\n(DeepSets)", "Model 2b\n(SetTrans.)"]
    w1_h0_vals = [
        sa_metrics["hbi_comparison_summary_nsf"]["mean_w1_H0_sigma"],
        sa_metrics["hbi_comparison_deepsets_nsf"]["mean_w1_H0_sigma"],
        cmp_st["mean_w1_H0_sigma"],
    ]
    w1_mu_vals = [
        sa_metrics["hbi_comparison_summary_nsf"]["mean_w1_mu_sigma"],
        sa_metrics["hbi_comparison_deepsets_nsf"]["mean_w1_mu_sigma"],
        cmp_st["mean_w1_mu_sigma"],
    ]
    xp = np.arange(3)
    ax.bar(xp - 0.18, w1_h0_vals, 0.34, color="#1f77b4", label=r"$W_1(H_0)/\sigma_{\mathrm{HBI}}$")
    ax.bar(xp + 0.18, w1_mu_vals, 0.34, color="#2ca02c", label=r"$W_1(\mu_m)/\sigma_{\mathrm{HBI}}$")
    for xi, (yh, ym) in enumerate(zip(w1_h0_vals, w1_mu_vals)):
        ax.text(xi - 0.18, yh + 0.012, f"{yh:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(xi + 0.18, ym + 0.012, f"{ym:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(models_x)
    ax.set_ylabel(r"Wasserstein-1 Distance vs. Grid HBI [$\sigma$]")
    ax.set_ylim(0, max(w1_h0_vals + w1_mu_vals) * 1.25)
    ax.set_title("25-Catalog Posterior Fidelity vs. Exact 2D Grid HBI")
    ax.legend()

    # Bottom-right: Full Stage A Quantitative Table
    ax = axes[1, 1]
    ax.axis("off")
    ref = out_payload["stage_a_phase2_ref"]
    kl_m = out_payload["marginal_h0_kl"]
    rows = [
        ["Metric (Stage A 2D)", "Grid HBI\n(M0)", "XGB\n(M1a)", "Summary\n(M1b)", "DeepSets\n(M2a)", "SetTrans\n(M2b)"],
        ["SBC/Cov Gate (M=1k)", "Exact Ref", "Point", "PASS" if ref["summary_nsf"]["all_pass"] else "FAIL",
         "PASS" if ref["deepsets_nsf"]["all_pass"] else "FAIL", "PASS" if sbc_st["all_coverage_gates_pass"] else "FAIL"],
        ["H0 68% Width", "—", "—", f"{ref['summary_nsf']['H0_w68']:.2f}", f"{ref['deepsets_nsf']['H0_w68']:.2f}",
         f"{sbc_st['marginal_coverage']['H0']['width68_median']:.2f}"],
        ["Joint ELPD [nats]", "—", "—", f"{ref['summary_nsf']['elpd']:.3f}", f"{ref['deepsets_nsf']['elpd']:.3f}",
         f"{sbc_st['elpd_mean']:.3f}"],
        ["Marg H0 KL [nats]", "—", "—", f"{kl_m['summary_nsf_mean_nats']:.3f}", f"{kl_m['deepsets_nsf_mean_nats']:.3f}",
         f"{kl_m['settransformer_nsf_mean_nats']:.3f}"],
        ["H0 Point RMSE", "—", f"{ref['xgb']['H0']['rmse']:.2f}", f"{ref['summary_nsf']['H0_rmse']:.2f}",
         f"{ref['deepsets_nsf']['H0_rmse']:.2f}", f"{sbc_st['point_rmse']['H0']['rmse']:.2f}"],
        ["vs HBI W1 (H0) [sig]", "0", "—", f"{ref['summary_nsf']['w1_H0']:.3f}", f"{ref['deepsets_nsf']['w1_H0']:.3f}",
         f"{cmp_st['mean_w1_H0_sigma']:.3f}"],
        ["vs HBI 2D JSD [nats]", "0", "—", f"{ref['summary_nsf']['jsd_2d']:.4f}", f"{ref['deepsets_nsf']['jsd_2d']:.4f}",
         f"{cmp_st['mean_jsd_2d_nats']:.4f}"],
        ["Infer Time (5k)", f"{ref['hbi_single_sec']:.1f} s", "<1 ms", f"{ref['summary_nsf']['ms_5k']:.1f} ms",
         f"{ref['deepsets_nsf']['ms_5k']:.1f} ms", f"{st_5k_ms:.1f} ms"],
    ]
    tbl = ax.table(
        cellText=rows[1:], colLabels=rows[0],
        colWidths=[0.28, 0.13, 0.11, 0.16, 0.16, 0.16],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    tbl.scale(1.0, 1.62)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#eaeaf2")
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * 1.38)
        if c == 0:
            cell.get_text().set_ha("left")
            cell.PAD = 0.04
    ax.set_title("Stage A Complete 4-Model Quantitative Benchmark", pad=10)

    fig.tight_layout()
    fig.savefig(out_dir / "exp2_stage_a_all_models.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[Stage A Complete] M2b gate_pass={sbc_st['all_coverage_gates_pass']}, "
          f"ELPD={sbc_st['elpd_mean']:.3f}, H0_w68={sbc_st['marginal_coverage']['H0']['width68_median']:.2f}, "
          f"W1_H0={cmp_st['mean_w1_H0_sigma']:.3f}sig, 2D_JSD={cmp_st['mean_jsd_2d_nats']:.4f}", flush=True)


if __name__ == "__main__":
    main()
