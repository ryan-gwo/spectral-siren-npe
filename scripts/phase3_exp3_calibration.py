"""Repeat the mass-feature ablation calibration on untouched simulated catalogs."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from phase3_common import load_or_generate_split, strip_ranks, wrap_npe_callables
from phase3_stage_c_calibration import load_model, log_scores
from spectral_siren_npe.calibration import holm_rank_rejections, marginal_h0_kl_info_gain, run_sbc_and_coverage
from spectral_siren_npe.latent_calibration import LatentGaussianNPE
from spectral_siren_npe.models import DeepSetsNPEEnsemble
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.selection import DetectorSNRModel


ROOT = Path(__file__).resolve().parents[1]
SPECS = ("stage_b", "stage_b_mmax", "stage_b_cutoffs", "stage_b_prime", "pure_pl_fixed", "pure_pl_free")


def audit_z_max():
    phase1 = json.loads((ROOT / "results/phase1/zmax_audit.json").read_text())
    original = json.loads((ROOT / "results/phase3/exp3_metrics.json").read_text())
    return {"stage_specific_tail_and_baseline_drift": phase1["gate_assessment"],
            "legacy_stress_test_corner_shifts": original["exp3b_mcmc_corner_shifts"]}


def main():
    torch.set_num_threads(2)
    cfg = yaml.safe_load((ROOT / "configs/phase3_exp2_exp3.yaml").read_text())
    ds_dir = ROOT / cfg["paths"]["dataset_dir"]
    ckpt_dir = ROOT / cfg["paths"]["checkpoint_dir"]
    out = ROOT / "results/phase3_calibrated"
    out.mkdir(parents=True, exist_ok=True)
    output = out / "exp3_fresh_calibration.json"
    n_events = cfg["n_events"]
    snr_model = DetectorSNRModel.from_yaml(ROOT / cfg["calibrated_snr_yaml"])
    noise = ObservationNoiseKernel()
    samples_path = ds_dir / f"exp3_fiducial_{cfg['exp3']['datasets']['n_fiducial']}.h5"
    with h5py.File(samples_path, "r") as handle:
        fiducials = {"pl_peak": handle["x_plp"][:], "pure_pl": handle["x_ppl"][:]}
    results = {"n_events": n_events, "n_independent_test_per_model": 1000, "models": {}, "zmax_audit": audit_z_max()}
    for i, key in enumerate(SPECS):
        prior = STAGE_PRIORS[key]
        seed = 6200 + i * 10
        train_folder = ROOT / "results/datasets/phase3_calibrated"
        input_path = train_folder / f"exp3_{key}_fresh_sbc.h5"
        theta, observed = load_or_generate_split(input_path, prior, 1000, n_events, snr_model, noise, 4.0, seed, 1, 250)
        original_path = ckpt_dir / (f"{key}_deepsets_nsf.pt" if key == "stage_b" else f"exp3_{key}_deepsets_nsf.pt")
        model_cfg = cfg["stage_b"]["model"] if key == "stage_b" else cfg["exp3"]["model"]
        original = load_model("deepsets_nsf", original_path, model_cfg, prior)
        checkpoint = [str(original_path.relative_to(ROOT))]
        if key == "stage_b":
            second = ckpt_dir / "stage_b_deepsets_nsf_seed543.pt"
            model = DeepSetsNPEEnsemble([original, load_model("deepsets_nsf", second, model_cfg, prior)]).eval()
            choice = "stage_b_equal_weight_ensemble"
            scores = {}
            checkpoint.append(str(second.relative_to(ROOT)))
        else:
            with h5py.File(ds_dir / f"exp3_{key}_n{n_events}_val.h5", "r") as handle:
                val_x, val_t = handle["x"][:], handle["theta"][:]
            fit_end = len(val_t) * 3 // 4
            alternatives = {"original": original,
                            "latent_gaussian": LatentGaussianNPE.fit(original, val_x[:fit_end], val_t[:fit_end], 0.1)}
            scores = {name: float(log_scores(alt, val_x[fit_end:], val_t[fit_end:]).mean())
                      for name, alt in alternatives.items()}
            choice = max(scores, key=scores.get)
            model = alternatives[choice]
            if choice == "latent_gaussian":
                cal_path = ROOT / f"results/checkpoints/phase3_calibrated/exp3_{key}.pt"
                cal_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(model.named_buffers(recurse=False)), cal_path)
                checkpoint.append(str(cal_path.relative_to(ROOT)))
        torch.manual_seed(seed + 1)
        sample, lp = wrap_npe_callables(model)
        sbc = run_sbc_and_coverage(sample, lp, observed, theta, prior.free_names, prior.low, prior.high,
                                   n_post_samples=1000, batch_size=16, seed=seed + 2)
        rejects = holm_rank_rejections(sbc["sbc"])
        gate = sbc["all_coverage_gates_pass"] and not rejects
        draws = np.concatenate([sample(batch, 1500)[0][:, :, 0] for batch in np.array_split(fiducials[prior.mass_model], 10)])
        widths = np.quantile(draws, 0.84, axis=1) - np.quantile(draws, 0.16, axis=1)
        kl = marginal_h0_kl_info_gain(draws)
        results["models"][key] = {"calibration_gate": gate, "checkpoints": checkpoint, "posterior": choice,
                                  "fresh_sbc_seed": seed, "sbc": strip_ranks(sbc), "rank_rejections": rejects,
                                  "validation_scores": scores, "fiducial_width68_median": float(np.median(widths)),
                                  "fiducial_h0_mean_marginal_kl": float(kl.mean())}
        output.write_text(json.dumps(results, indent=2, allow_nan=False))
        print(f"{key}: {sbc['coverage_pass_count']}/{sbc['coverage_total_checks']}, rank rejections {len(rejects)}", flush=True)
    cells = [results["models"][key] for key in ("stage_b", "stage_b_cutoffs", "pure_pl_fixed", "pure_pl_free")]
    results["quality_gate"] = {"matched_factorial_interpretation_allowed": all(cell["calibration_gate"] for cell in cells),
        "all_boundary_release_models_pass": all(row["calibration_gate"] for row in results["models"].values())}
    results["factorial_diagnostic"] = {name: float(cells[3][name] - cells[2][name] - cells[1][name] + cells[0][name])
                                        for name in ("fiducial_width68_median", "fiducial_h0_mean_marginal_kl")}
    output.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
