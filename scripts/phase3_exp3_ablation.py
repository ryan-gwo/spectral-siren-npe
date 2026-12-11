"""Phase 3 Step 3: Exp 3 Boundary Release Sensitivity, 2x2 Matched Ablation & z_max Audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from spectral_siren_npe.calibration import marginal_h0_kl_info_gain, run_sbc_and_coverage
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi_mcmc import MCMCHBI
from spectral_siren_npe.models import DeepSetsNPE
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS, PriorSpec
from spectral_siren_npe.selection import DetectorSNRModel, PopulationSelectionIntegrator
from spectral_siren_npe.simulator import CatalogSimulator, simulate_dataset_hdf5
from spectral_siren_npe.train import NPETrainConfig, train_npe_model
from scripts.phase3_common import load_or_generate_split, strip_ranks, wrap_npe_callables


def bootstrap_ci(arr: np.ndarray, stat_fn, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    val = float(stat_fn(arr))
    n = len(arr)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = stat_fn(arr[idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return val, float(lo), float(hi)


def bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, stat_fn, n_boot: int = 2000, seed: int = 42
) -> Tuple[float, float, float]:
    """Two-sample independent bootstrap CI for stat_fn(b) - stat_fn(a)."""
    rng = np.random.default_rng(seed)
    val = float(stat_fn(b) - stat_fn(a))
    na, nb = len(a), len(b)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ia = rng.integers(0, na, size=na)
        ib = rng.integers(0, nb, size=nb)
        boots[i] = stat_fn(b[ib]) - stat_fn(a[ia])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return val, float(lo), float(hi)


def _eval_zmax_mcmc_worker(
    task: Tuple[float, Dict[str, float], PriorSpec, np.ndarray],
) -> Tuple[str, Dict[str, Any]]:
    zm, snr_params, prior_bp, cat0 = task
    cosmo_w = CosmologyTable(z_max=10.5, n_z=2000)
    snr_w = DetectorSNRModel(**snr_params)
    noise_w = ObservationNoiseKernel()
    eng_z = MCMCHBI(cosmo_w, snr_w, noise_w, prior=prior_bp, z_max=zm)
    res_z = eng_z.sample_posterior(
        cat0, n_walkers=32, n_burn=350, n_steps=650, is_seed=42, mcmc_seed=303
    )
    print(
        f"[Exp 3b MCMC] z_max={zm:.1f} done in {res_z['elapsed_sec']:.1f}s "
        f"(ESS_min={res_z['mcmc_ess_min']:.0f}, max_rhat={max(res_z['split_rhat'].values()):.3f})",
        flush=True,
    )
    return f"{zm:.1f}", res_z["summary"]


def eval_fiducial_h0_metrics(
    model: DeepSetsNPE, x_fid: np.ndarray, param_names: Sequence[str], low: np.ndarray, high: np.ndarray
) -> Dict[str, Any]:
    """Evaluate per-catalog H0 68% CI width and marginal H0 KL on matched fiducial catalogs."""
    model = model.cpu()
    model.eval()
    h0_idx = list(param_names).index("H0")
    samps = []
    with torch.no_grad():
        for st in range(0, len(x_fid), 64):
            sb, _ = model.sample_posterior(torch.as_tensor(x_fid[st : st + 64], dtype=torch.float32), n_samples=1500)
            samps.append(sb.cpu().numpy()[:, :, h0_idx])
    h0_samps = np.concatenate(samps, axis=0)  # (M_fid, 1500)
    w68 = np.quantile(h0_samps, 0.84, axis=1) - np.quantile(h0_samps, 0.16, axis=1)
    med = np.median(h0_samps, axis=1)
    kl = marginal_h0_kl_info_gain(h0_samps, float(low[h0_idx]), float(high[h0_idx]))

    w_m, w_lo, w_hi = bootstrap_ci(w68, np.median, seed=101)
    kl_m, kl_lo, kl_hi = bootstrap_ci(kl, np.mean, seed=102)
    return {
        "w68_arr": w68,
        "kl_arr": kl,
        "med_arr": med,
        "w68_median": w_m,
        "w68_ci95": [w_lo, w_hi],
        "kl_mean": kl_m,
        "kl_ci95": [kl_lo, kl_hi],
        "bias_mean": float(np.mean(med - 70.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Exp 3 Boundary Ablation & z_max Stability")
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()
    reuse = not args.no_reuse

    with open("configs/phase3_exp2_exp3.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p_cfg = cfg["paths"]
    out_dir = Path(p_cfg["output_dir"])
    ds_dir = Path(p_cfg["dataset_dir"])
    ckpt_dir = Path(p_cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ecfg = cfg["exp3"]
    dcfg = ecfg["datasets"]
    mcfg = ecfg["model"]
    tcfg = ecfg["training"]
    z_max = float(cfg["z_max"])
    n_events = int(cfg["n_events"])

    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel.from_yaml(cfg["calibrated_snr_yaml"])
    noise = ObservationNoiseKernel()

    # Model list for Exp 3(a):
    # Stage B 4D reuses Stage B datasets & checkpoint; 5 new models train with matched DeepSetsNPE (probit)
    specs = [
        ("stage_b", "4D Peak Fixed Cutoffs\n(m_max=85, dm=0)"),
        ("stage_b_mmax", "5D Peak + Free m_max\n(m_min=5, dm=0)"),
        ("stage_b_cutoffs", "6D Peak + Free Cutoffs\n(m_min, m_max free)"),
        ("stage_b_prime", "7D Peak + Free Cutoffs+dm\n(Stage B' full)"),
        ("pure_pl_fixed", "3D Pure PL Fixed Cutoffs\n(No-Peak, Fixed)"),
        ("pure_pl_free", "5D Pure PL Free Cutoffs\n(No-Peak, Free)"),
    ]

    tc = NPETrainConfig(
        epochs=int(tcfg["epochs"]),
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]),
        min_lr=float(tcfg["min_lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        grad_clip=float(tcfg["grad_clip"]),
        warmup_epochs=int(tcfg["warmup_epochs"]),
        patience=int(tcfg["patience"]),
        device=str(tcfg["device"]),
        seed=int(tcfg["seed"]),
    )

    # Generate matched 200-catalog fiducial evaluation sets (one pl_peak, one pure_pl)
    fid_rng = np.random.default_rng(int(dcfg["seed_fiducial"]))
    n_fid = int(dcfg["n_fiducial"])
    fid_cache = ds_dir / f"exp3_fiducial_{n_fid}.h5"
    if fid_cache.exists():
        with h5py.File(fid_cache, "r") as f:
            x_fid_plp = f["x_plp"][:]
            x_fid_ppl = f["x_ppl"][:]
    else:
        print(f"[Exp 3] Generating matched {n_fid}-catalog fiducial test sets (pl_peak & pure_pl)...", flush=True)
        sim_plp = CatalogSimulator(cosmo, snr_model, noise, z_max=z_max, mass_model_name="pl_peak")
        sim_ppl = CatalogSimulator(cosmo, snr_model, noise, z_max=z_max, mass_model_name="pure_pl")
        fid_plp_params = STAGE_PRIORS["stage_b"].to_param_dict([70.0, 35.0, 3.4, 2.7])
        fid_ppl_params = STAGE_PRIORS["pure_pl_fixed"].to_param_dict([70.0, 3.4, 2.7])
        x_fid_plp = np.stack([sim_plp.simulate_catalog(fid_plp_params, n_events, fid_rng).astype(np.float32) for _ in range(n_fid)], axis=0)
        x_fid_ppl = np.stack([sim_ppl.simulate_catalog(fid_ppl_params, n_events, fid_rng).astype(np.float32) for _ in range(n_fid)], axis=0)
        with h5py.File(fid_cache, "w") as f:
            f.create_dataset("x_plp", data=x_fid_plp, compression="gzip")
            f.create_dataset("x_ppl", data=x_fid_ppl, compression="gzip")

    results_exp3a: Dict[str, Any] = {}
    fid_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    models_loaded: Dict[str, DeepSetsNPE] = {}

    for idx_m, (name, label) in enumerate(specs):
        prior = STAGE_PRIORS[name]
        if name == "stage_b":
            # Reuse Stage B train stats, test SBC holdout, and trained DeepSetsNPE checkpoint!
            with h5py.File(ds_dir / f"stage_b_n{n_events}_train.h5", "r") as f:
                tr_x = f["x"][:]
            with h5py.File(ds_dir / f"stage_b_n{n_events}_test_sbc.h5", "r") as f:
                te_th, te_x = f["theta"][:], f["x"][:]
            ckpt_p = ckpt_dir / "stage_b_deepsets_nsf.pt"
            if not ckpt_p.exists():
                raise RuntimeError("Stage B DeepSets checkpoint must be trained before Exp 3!")
            x_mean = tr_x.mean(axis=(0, 1))
            x_std = tr_x.std(axis=(0, 1))
            m_obj = DeepSetsNPE(
                low=prior.low, high=prior.high, in_dim=4,
                hidden_dim=int(mcfg["hidden_dim"]), cond_dim=int(mcfg["cond_dim"]),
                transforms=int(mcfg["transforms"]), bins=int(mcfg["bins"]),
                flow_hidden=tuple(int(v) for v in mcfg["flow_hidden"]),
                x_mean=x_mean, x_std=x_std, transform_mode=str(mcfg["transform_mode"]),
            )
            ckpt_obj = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m_obj.load_state_dict(ckpt_obj["state_dict"])
            with open(out_dir / "stage_b_metrics.json", "r", encoding="utf-8") as f:
                sb_m = json.load(f)
            sbc_d = sb_m["sbc_deepsets_nsf"]
            print(f"[Exp 3a] Reusing Stage B 4D DeepSetsNPE (cov={sbc_d['coverage_pass_count']}/{sbc_d['coverage_total_checks']})", flush=True)
        else:
            seed_base = 3400 + 20 * idx_m
            tr_th, tr_x = load_or_generate_split(
                ds_dir / f"exp3_{name}_n{n_events}_train.h5", prior, int(dcfg["n_train"]), n_events,
                snr_model, noise, z_max, seed_base + 1, int(dcfg["n_workers"]), int(dcfg["chunk_size"]),
            )
            va_th, va_x = load_or_generate_split(
                ds_dir / f"exp3_{name}_n{n_events}_val.h5", prior, int(dcfg["n_val"]), n_events,
                snr_model, noise, z_max, seed_base + 2, int(dcfg["n_workers"]), int(dcfg["chunk_size"]),
            )
            te_th, te_x = load_or_generate_split(
                ds_dir / f"exp3_{name}_n{n_events}_test_sbc.h5", prior, int(dcfg["n_test_sbc"]), n_events,
                snr_model, noise, z_max, seed_base + 3, int(dcfg["n_workers"]), int(dcfg["chunk_size"]),
            )
            x_mean = tr_x.mean(axis=(0, 1))
            x_std = tr_x.std(axis=(0, 1))
            m_obj = DeepSetsNPE(
                low=prior.low, high=prior.high, in_dim=4,
                hidden_dim=int(mcfg["hidden_dim"]), cond_dim=int(mcfg["cond_dim"]),
                transforms=int(mcfg["transforms"]), bins=int(mcfg["bins"]),
                flow_hidden=tuple(int(v) for v in mcfg["flow_hidden"]),
                x_mean=x_mean, x_std=x_std, transform_mode=str(mcfg["transform_mode"]),
            )
            ckpt_p = ckpt_dir / f"exp3_{name}_deepsets_nsf.pt"
            if reuse and ckpt_p.exists():
                print(f"[Exp 3a {name}] Reusing checkpoint {ckpt_p.name}...", flush=True)
                m_obj.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=False)["state_dict"])
            else:
                print(f"[Exp 3a {name}] Training DeepSetsNPE on {tc.device}...", flush=True)
                train_npe_model(m_obj, tr_x, tr_th, va_x, va_th, tc, ckpt_p, permute_events=True)

            print(f"[Exp 3a {name}] Running M=1,000 SBC & Coverage...", flush=True)
            sfn, lpfn = wrap_npe_callables(m_obj)
            sbc_d = strip_ranks(
                run_sbc_and_coverage(
                    sfn, lpfn, te_x, te_th, prior.free_names, prior.low, prior.high,
                    n_post_samples=1000, seed=700 + idx_m,
                )
            )

        models_loaded[name] = m_obj
        x_fid_eval = x_fid_plp if prior.mass_model == "pl_peak" else x_fid_ppl
        fid_eval = eval_fiducial_h0_metrics(m_obj, x_fid_eval, prior.free_names, prior.low, prior.high)
        fid_arrays[name] = {"w68": fid_eval.pop("w68_arr"), "kl": fid_eval.pop("kl_arr"), "med": fid_eval.pop("med_arr")}
        results_exp3a[name] = {
            "label": label,
            "dim": len(prior.free_names),
            "mass_model": prior.mass_model,
            "prior_averaged_sbc": {
                "coverage_pass_count": sbc_d["coverage_pass_count"],
                "coverage_total_checks": sbc_d["coverage_total_checks"],
                "h0_and_tarp_gates_pass": sbc_d["h0_and_tarp_gates_pass"],
                "H0_w68_median": sbc_d["marginal_coverage"]["H0"]["width68_median"],
                "H0_w68_iqr": sbc_d["marginal_coverage"]["H0"]["width68_iqr"],
                "marginal_h0_kl_mean": sbc_d["marginal_h0_kl_mean_nats"],
                "marginal_h0_kl_se": sbc_d["marginal_h0_kl_se_nats"],
                "H0_ks_pval": sbc_d["sbc"]["H0"]["ks_pvalue"],
            },
            "matched_fiducial_200": fid_eval,
        }
        print(
            f"[Exp 3a {name}] gate={sbc_d['h0_and_tarp_gates_pass']} ({sbc_d['coverage_pass_count']}/{sbc_d['coverage_total_checks']}) "
            f"| Prior H0_w68={sbc_d['marginal_coverage']['H0']['width68_median']:.2f}, KL={sbc_d['marginal_h0_kl_mean_nats']:.3f} "
            f"| Fiducial H0_w68={fid_eval['w68_median']:.2f}, KL={fid_eval['kl_mean']:.3f}",
            flush=True,
        )

    # Compute 2x2 factorial main effects and interaction on matched fiducial (and prior-avg)
    # Cells: Peak+Fixed = stage_b, Peak+Free = stage_b_cutoffs, NoPeak+Fixed = pure_pl_fixed, NoPeak+Free = pure_pl_free
    diff_w_peak = fid_arrays["stage_b_cutoffs"]["w68"] - fid_arrays["stage_b"]["w68"]
    diff_w_nopeak = fid_arrays["pure_pl_free"]["w68"] - fid_arrays["pure_pl_fixed"]["w68"]
    int_w68, int_w68_lo, int_w68_hi = bootstrap_diff_ci(diff_w_peak, diff_w_nopeak, np.median, seed=201)

    diff_kl_peak = fid_arrays["stage_b_cutoffs"]["kl"] - fid_arrays["stage_b"]["kl"]
    diff_kl_nopeak = fid_arrays["pure_pl_free"]["kl"] - fid_arrays["pure_pl_fixed"]["kl"]
    int_kl, int_kl_lo, int_kl_hi = bootstrap_diff_ci(diff_kl_peak, diff_kl_nopeak, np.mean, seed=202)

    factorial_2x2 = {
        "fiducial_cutoff_penalty_with_peak_w68": float(np.median(diff_w_peak)),
        "fiducial_cutoff_penalty_without_peak_w68": float(np.median(diff_w_nopeak)),
        "fiducial_interaction_w68_median": int_w68,
        "fiducial_interaction_w68_ci95": [int_w68_lo, int_w68_hi],
        "fiducial_cutoff_kl_loss_with_peak": float(np.mean(diff_kl_peak)),
        "fiducial_cutoff_kl_loss_without_peak": float(np.mean(diff_kl_nopeak)),
        "fiducial_interaction_kl_mean": int_kl,
        "fiducial_interaction_kl_ci95": [int_kl_lo, int_kl_hi],
    }

    # --- Exp 3(b): Extreme Prior Corner z_max in {2.5, 3.0, 4.0} Audit ---
    print("[Exp 3b] Running Stage B'/C corner z_max tail & posterior stability audit...", flush=True)
    zcfg = ecfg["zmax_audit"]
    zmax_vals = [float(z) for z in zcfg["zmax_grid"]]
    n_mc_tail = int(zcfg["n_mc_tail"])
    p_int_4 = PopulationSelectionIntegrator(cosmo, snr_model, z_max=4.0, mass_model_name="pl_peak")

    corners = {
        "fiducial": STAGE_PRIORS["stage_c"].to_param_dict([70.0, 35.0, 3.4, 2.7, 0.04, 3.5, 5.0, 85.0, 0.0, 1.1]),
        "stage_b_prime_corner": STAGE_PRIORS["stage_b_prime"].to_param_dict([115.0, 42.0, 1.8, 4.8, 5.0, 108.0, 0.0]),
        "stage_c_corner": STAGE_PRIORS["stage_c"].to_param_dict([115.0, 42.0, 1.8, 4.8, 0.20, 3.5, 5.0, 108.0, 0.0, 3.0]),
        "exp7_small_xi0_preview": {**STAGE_PRIORS["stage_c"].to_param_dict([115.0, 42.0, 1.8, 4.8, 0.20, 3.5, 5.0, 108.0, 0.0, 3.0]), "xi0": 0.3},
    }
    tail_audit: Dict[str, Dict[str, float]] = {}
    for c_name, c_par in corners.items():
        tail_audit[c_name] = {}
        for zm in zmax_vals:
            tail_audit[c_name][f"z_{zm:.1f}_to_8.0"] = float(
                p_int_4.tail_fraction_between(c_par, z_low=zm, z_high=8.0, n_samples=n_mc_tail, seed=888)
            )
        if c_name == "exp7_small_xi0_preview":
            for zm in (5.0, 6.0):
                tail_audit[c_name][f"z_{zm:.1f}_to_8.0"] = float(
                    p_int_4.tail_fraction_between(c_par, z_low=zm, z_high=8.0, n_samples=n_mc_tail, seed=889)
                )

    # Actual posterior stability on Stage B' corner using shared catalog + matched-seed MCMCHBI & NPE
    corner_sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0, mass_model_name="pl_peak")
    c_rng = np.random.default_rng(919)
    corner_cats = np.stack(
        [corner_sim.simulate_catalog(corners["stage_b_prime_corner"], n_events, c_rng).astype(np.float32)
         for _ in range(int(zcfg["n_corner_catalogs"]))],
        axis=0,
    )
    # MCMC HBI on corner catalog #0 across z_max in {2.5, 3.0, 4.0} with fixed is_seed=42 (3 spawn workers)
    prior_bp = STAGE_PRIORS["stage_b_prime"]
    z_tasks = [(zm, snr_model.to_dict(), prior_bp, corner_cats[0]) for zm in zmax_vals]
    with ProcessPoolExecutor(
        max_workers=min(3, len(z_tasks)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as ex:
        mcmc_by_zmax = dict(ex.map(_eval_zmax_mcmc_worker, z_tasks))

    ref_h0 = mcmc_by_zmax["4.0"]["H0"]
    mcmc_shifts = {}
    for zm in (2.5, 3.0):
        cur = mcmc_by_zmax[f"{zm:.1f}"]["H0"]
        mcmc_shifts[f"z_{zm:.1f}_vs_4.0"] = {
            "delta_median_over_sigma": abs(cur["median"] - ref_h0["median"]) / max(ref_h0["std"], 1e-6),
            "delta_width68_over_sigma": abs(cur["width68"] - ref_h0["width68"]) / max(ref_h0["std"], 1e-6),
        }

    # NPE corner stability across catalogs simulated with z_max=2.5, 3.0, 4.0
    m_bp = models_loaded["stage_b_prime"].cpu()
    m_bp.eval()
    npe_z_stats = {}
    with torch.no_grad():
        for zm in zmax_vals:
            sim_zm = CatalogSimulator(cosmo, snr_model, noise, z_max=zm, mass_model_name="pl_peak")
            zm_rng = np.random.default_rng(919)
            cats_zm = np.stack(
                [sim_zm.simulate_catalog(corners["stage_b_prime_corner"], n_events, zm_rng).astype(np.float32)
                 for _ in range(int(zcfg["n_corner_catalogs"]))],
                axis=0,
            )
            s_zm, _ = m_bp.sample_posterior(torch.from_numpy(cats_zm), n_samples=1500)
            h0_zm = s_zm[:, :, 0].numpy()
            npe_z_stats[f"{zm:.1f}"] = {
                "mean_median_H0": float(np.mean(np.median(h0_zm, axis=1))),
                "mean_w68_H0": float(np.mean(np.quantile(h0_zm, 0.84, axis=1) - np.quantile(h0_zm, 0.16, axis=1))),
                "mean_std_H0": float(np.mean(np.std(h0_zm, axis=1))),
            }

    npe_ref = npe_z_stats["4.0"]
    npe_shifts = {
        f"z_{zm:.1f}_vs_4.0": {
            "delta_mean_median_over_sigma": abs(npe_z_stats[f"{zm:.1f}"]["mean_median_H0"] - npe_ref["mean_median_H0"]) / npe_ref["mean_std_H0"],
            "delta_mean_w68_over_sigma": abs(npe_z_stats[f"{zm:.1f}"]["mean_w68_H0"] - npe_ref["mean_w68_H0"]) / npe_ref["mean_std_H0"],
        }
        for zm in (2.5, 3.0)
    }

    exp3_out = {
        "exp3a_models": results_exp3a,
        "exp3a_factorial_2x2": factorial_2x2,
        "exp3b_tail_fractions": tail_audit,
        "exp3b_mcmc_corner_shifts": mcmc_shifts,
        "exp3b_mcmc_by_zmax": mcmc_by_zmax,
        "exp3b_npe_corner_stats": npe_z_stats,
        "exp3b_npe_corner_shifts": npe_shifts,
    }
    with open(out_dir / "exp3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(exp3_out, f, indent=2)

    # --- Plot 1: exp3_boundary_release.png ---
    ladder = ["stage_b", "stage_b_mmax", "stage_b_cutoffs", "stage_b_prime"]
    ladder_lbls = [
        "Stage B (4D)\nFixed Cutoffs",
        "+ Free m_max\n(5D)",
        "+ Free (m_min,m_max)\n(6D)",
        "+ Free delta_m\n(Stage B' 7D)",
    ]
    xp = np.arange(4)
    w_prior = [results_exp3a[k]["prior_averaged_sbc"]["H0_w68_median"] for k in ladder]
    w_fid = [results_exp3a[k]["matched_fiducial_200"]["w68_median"] for k in ladder]
    w_fid_err = [
        [r["w68_median"] - r["w68_ci95"][0] for r in [results_exp3a[k]["matched_fiducial_200"] for k in ladder]],
        [r["w68_ci95"][1] - r["w68_median"] for r in [results_exp3a[k]["matched_fiducial_200"] for k in ladder]],
    ]
    kl_prior = [results_exp3a[k]["prior_averaged_sbc"]["marginal_h0_kl_mean"] for k in ladder]
    kl_fid = [results_exp3a[k]["matched_fiducial_200"]["kl_mean"] for k in ladder]
    kl_fid_err = [
        [r["kl_mean"] - r["kl_ci95"][0] for r in [results_exp3a[k]["matched_fiducial_200"] for k in ladder]],
        [r["kl_ci95"][1] - r["kl_mean"] for r in [results_exp3a[k]["matched_fiducial_200"] for k in ladder]],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    bw = 0.34
    axes[0].bar(xp - bw / 2, w_prior, bw, color="#6baed6", label="Prior-Averaged SBC (M=1,000)")
    axes[0].bar(xp + bw / 2, w_fid, bw, color="#08519c", yerr=w_fid_err, capsize=4, label="Matched Fiducial (M=200)")
    for xi, (yp, yf) in enumerate(zip(w_prior, w_fid)):
        axes[0].text(xi - bw / 2, yp + 0.4, f"{yp:.1f}", ha="center", va="bottom", fontsize=8.2)
        axes[0].text(xi + bw / 2, yf + 1.0, f"{yf:.1f}", ha="center", va="bottom", fontsize=8.2)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(ladder_lbls, fontsize=8.8)
    axes[0].set_ylabel(r"Median $H_0$ 68% CI Width [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]")
    axes[0].set_ylim(0, max(w_prior + w_fid) * 1.24)
    axes[0].set_title(r"$H_0$ Precision Sensitivity to Mass Cutoff Release")
    axes[0].legend(fontsize=8.2)

    axes[1].bar(xp - bw / 2, kl_prior, bw, color="#74c476", label="Prior-Averaged SBC (M=1,000)")
    axes[1].bar(xp + bw / 2, kl_fid, bw, color="#006d2c", yerr=kl_fid_err, capsize=4, label="Matched Fiducial (M=200)")
    for xi, (yp, yf) in enumerate(zip(kl_prior, kl_fid)):
        axes[1].text(xi - bw / 2, yp + 0.015, f"{yp:.2f}", ha="center", va="bottom", fontsize=8.2)
        axes[1].text(xi + bw / 2, yf + 0.03, f"{yf:.2f}", ha="center", va="bottom", fontsize=8.2)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(ladder_lbls, fontsize=8.8)
    axes[1].set_ylabel(r"Marginal $D_{\mathrm{KL}}(q(H_0|\mathcal{D}) \,\|\, \mathcal{U}(40,120))$ [nats]")
    axes[1].set_ylim(0, max(kl_prior + kl_fid) * 1.24)
    axes[1].set_title(r"$H_0$ Information Gain Under Progressive Boundary Release")
    axes[1].legend(fontsize=8.2)

    fig.suptitle("Exp 3(a): Mass Boundary Release Sensitivity (Matched DeepSets + Probit-NSF, N=150)", y=1.02, fontsize=12.0)
    fig.tight_layout()
    fig.savefig(out_dir / "exp3_boundary_release.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: exp3_2x2_interaction.png ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    x2 = np.array([0, 1])
    for ax, metric_key, ci_key, ylabel, title, int_val, int_ci in [
        (
            axes[0], "w68_median", "w68_ci95",
            r"Fiducial $H_0$ 68% CI Width [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]",
            r"2x2 Interaction on $H_0$ 68% CI Width",
            int_w68, [int_w68_lo, int_w68_hi],
        ),
        (
            axes[1], "kl_mean", "kl_ci95",
            r"Fiducial Marginal $H_0$ KL Info Gain [nats]",
            r"2x2 Interaction on Marginal $H_0$ KL",
            int_kl, [int_kl_lo, int_kl_hi],
        ),
    ]:
        y_pk = [results_exp3a["stage_b"]["matched_fiducial_200"][metric_key],
                results_exp3a["stage_b_cutoffs"]["matched_fiducial_200"][metric_key]]
        c_pk = [results_exp3a["stage_b"]["matched_fiducial_200"][ci_key],
                results_exp3a["stage_b_cutoffs"]["matched_fiducial_200"][ci_key]]
        e_pk = [[y_pk[i] - c_pk[i][0] for i in range(2)], [c_pk[i][1] - y_pk[i] for i in range(2)]]

        y_np = [results_exp3a["pure_pl_fixed"]["matched_fiducial_200"][metric_key],
                results_exp3a["pure_pl_free"]["matched_fiducial_200"][metric_key]]
        c_np = [results_exp3a["pure_pl_fixed"]["matched_fiducial_200"][ci_key],
                results_exp3a["pure_pl_free"]["matched_fiducial_200"][ci_key]]
        e_np = [[y_np[i] - c_np[i][0] for i in range(2)], [c_np[i][1] - y_np[i] for i in range(2)]]

        ax.errorbar(x2 - 0.03, y_pk, yerr=e_pk, fmt="o-", color="#1f77b4", lw=2.2, ms=7, capsize=5,
                    label=r"Peak Model ($\lambda_{\mathrm{peak}}=0.04$, $\mu_m=35 M_\odot$)")
        ax.errorbar(x2 + 0.03, y_np, yerr=e_np, fmt="s--", color="#d62728", lw=2.2, ms=7, capsize=5,
                    label=r"No-Peak Model (Pure Power-Law, $\lambda_{\mathrm{peak}}=0$)")
        ax.set_xticks(x2)
        ax.set_xticklabels(["Fixed Cutoffs\n(m_min=5, m_max=85)", "Free Cutoffs\n(m_min, m_max free)"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.2)
        ax.text(
            0.04, 0.06,
            f"Interaction = {int_val:+.2f} (95% CI [{int_ci[0]:+.2f}, {int_ci[1]:+.2f}])",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="wheat", alpha=0.75),
            fontsize=8.5,
        )

    fig.suptitle(r"Exp 3(a): Matched-Model 2x2 Ablation (Peak/No-Peak x Fixed/Free Cutoffs, M=200 Fiducial)", y=1.02, fontsize=11.8)
    fig.tight_layout()
    fig.savefig(out_dir / "exp3_2x2_interaction.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: exp3_zmax_stability.png ---
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    ax = axes[0]
    for cname, lbl, col, mk in [
        ("fiducial", "Fiducial Stage C (H0=70, kap=2.7)", "#1f77b4", "o"),
        ("stage_b_prime_corner", "Stage B' Corner (H0=115, kap=4.8, mmax=108)", "#2ca02c", "s"),
        ("stage_c_corner", "Stage C Corner (+ lam=0.20, bq=3.0)", "#ff7f0e", "^"),
        ("exp7_small_xi0_preview", "Exp 7 Corner Preview (xi0=0.3 -> needs zmax=8)", "#d62728", "D"),
    ]:
        zs = [2.5, 3.0, 4.0]
        ys = [tail_audit[cname][f"z_{z:.1f}_to_8.0"] * 100.0 for z in zs]
        ax.semilogy(zs, np.maximum(ys, 1e-4), f"{mk}-", color=col, lw=1.8, ms=6, label=lbl)
    ax.axhline(0.5, color="k", ls="--", lw=1.2, label="Phase 1/3 Tolerance (< 0.5%)")
    ax.set_xlabel(r"Simulator Redshift Cutoff $z_{\max}$")
    ax.set_ylabel(r"Detected Tail Fraction $z > z_{\max}$ [%]")
    ax.set_title(r"Extreme Corner High-$z$ Tail Leakage vs. $z_{\max}$")
    ax.set_xticks([2.5, 3.0, 4.0])
    ax.set_ylim(5e-4, 50.0)
    ax.legend(fontsize=7.8, loc="lower left")

    ax = axes[1]
    z_pairs = ["z_max: 2.5 -> 4.0", "z_max: 3.0 -> 4.0"]
    xq = np.arange(2)
    m_med = [mcmc_shifts["z_2.5_vs_4.0"]["delta_median_over_sigma"] * 100.0,
             mcmc_shifts["z_3.0_vs_4.0"]["delta_median_over_sigma"] * 100.0]
    m_w68 = [mcmc_shifts["z_2.5_vs_4.0"]["delta_width68_over_sigma"] * 100.0,
             mcmc_shifts["z_3.0_vs_4.0"]["delta_width68_over_sigma"] * 100.0]
    n_med = [npe_shifts["z_2.5_vs_4.0"]["delta_mean_median_over_sigma"] * 100.0,
             npe_shifts["z_3.0_vs_4.0"]["delta_mean_median_over_sigma"] * 100.0]
    n_w68 = [npe_shifts["z_2.5_vs_4.0"]["delta_mean_w68_over_sigma"] * 100.0,
             npe_shifts["z_3.0_vs_4.0"]["delta_mean_w68_over_sigma"] * 100.0]
    bw2 = 0.18
    ax.bar(xq - 1.5 * bw2, m_med, bw2, color="black", label=r"MCMC HBI $|\Delta \mathrm{med}| / \sigma$")
    ax.bar(xq - 0.5 * bw2, m_w68, bw2, color="dimgray", label=r"MCMC HBI $|\Delta w_{68}| / \sigma$")
    ax.bar(xq + 0.5 * bw2, n_med, bw2, color="#1f77b4", label=r"DeepSets NPE $|\Delta \mathrm{med}| / \sigma$")
    ax.bar(xq + 1.5 * bw2, n_w68, bw2, color="#6baed6", label=r"DeepSets NPE $|\Delta w_{68}| / \sigma$")
    ax.axhline(2.0, color="crimson", ls="--", lw=1.2, label="Gate Threshold (< 2.0% of sigma)")
    ax.set_xticks(xq)
    ax.set_xticklabels(z_pairs)
    ax.set_ylabel(r"Relative $H_0$ Posterior Shift [% of $\sigma_{H_0}$]")
    ax.set_ylim(0, max(m_med + m_w68 + n_med + n_w68 + [2.5]) * 1.25)
    ax.set_title(r"Stage B' Corner $H_0$ Posterior Stability Across $z_{\max}$")
    ax.legend(fontsize=7.8)

    fig.suptitle(r"Exp 3(b): Stage B'/C Corner $z_{\max}$ Tail Leakage & Posterior Convergence", y=1.02, fontsize=12.0)
    fig.tight_layout()
    fig.savefig(out_dir / "exp3_zmax_stability.png", bbox_inches="tight")
    plt.close(fig)
    print("[Exp 3 Complete] Saved metrics & all 3 Exp 3 figures.", flush=True)


if __name__ == "__main__":
    main()
