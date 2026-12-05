"""Collect compact conclusions and fingerprint the local research inputs they use."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as meta
import json
from pathlib import Path
import platform
import subprocess

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "deliverables/validation"


def read(path):
    return json.loads((ROOT / path).read_text())


def write(target, data):
    (OUT / target).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def catalog_structure(precision):
    """Describe the worst W1 catalog versus neighbors in injected parameter space."""
    case = precision["benchmark"]["historical_extremes_by_test_id"]["w1_H0_sigma"]
    with h5py.File(ROOT / precision["splits"]["test_sbc"]["path"]) as data:
        truth, observed = data["theta"][:], data["x"][:]
    dw = [10, 3]
    nearby = np.all(np.abs(truth - truth[case]) <= dw, axis=1)
    nearby[case] = False
    medians = np.median(observed, axis=1)
    upper, lower = np.quantile(observed, [.75, .25], axis=1)
    spreads = upper - lower
    return {
        "test_catalog_id": case,
        "exploratory_matching_injection_tolerance_H0_and_mu": dw,
        "neighbor_count_excluding_case": int(nearby.sum()),
        "feature_order": ["ln_chirp_mass_det", "q", "ln_distance", "ln_distance_sigma"],
        "case_median_feature": medians[case].tolist(),
        "case_iqr_feature": spreads[case].tolist(),
        "neighbor_fraction_below_case_median_feature": np.mean(medians[nearby] < medians[case], axis=0).tolist(),
        "neighbor_fraction_below_case_iqr_feature": np.mean(spreads[nearby] < spreads[case], axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-base", default="e0c537b",
                        help="Original Phase 2 commit used as the historical project pointer")
    args = parser.parse_args()
    precision = read("deliverables/validation/stage_a_precision.json")
    calibration = read("results/phase2/stage_a_metrics.json")
    grid = read("results/phase2/grid_refinement_audit.json")
    inner = read("deliverables/validation/hbi_refinement.json")
    box = read("deliverables/validation/flow_box_refinement.json")
    gw = read("deliverables/validation/gwtc5_reaudit.json")
    confirmations = read("results/phase3_calibrated/stage_b_independent_confirmation.json")["models"]
    ext4 = read("results/phase4_full/exp4_fixed_n.json")["direct"]
    recombination = read("results/phase4_full/exp4_recombination.json")["300"]
    sizes = {}
    dataset_paths = []
    for n in ext4:
        run = ext4[n]
        path = f"results/datasets/phase4_full/exp4_n{n}_test.h5"
        with h5py.File(ROOT / path) as handle:
            assert handle["x"].shape == (1000, int(n), 4)
            setup = {k: handle.attrs[k] for k in ("z_max", "prior_name", "free_names", "fixed_params",
                                                 "evolution_mode", "coevolve_cutoffs")}
            assert int(handle.attrs["seed"]) == run["test_seed"]
        dataset_paths.extend([path, run["checkpoint"]])
        sizes[n] = {
            "setup": setup, "test_seed": run["test_seed"], "coverage_pass_count": run["sbc"]["coverage_pass_count"],
            "rank_rejections": run["holm_rank_rejections"], "gate": run["calibration_gate"],
            "median_sd_over_post_median": run["sbc"]["marginal_coverage"]["H0"]["std_over_median_median"],
        }
    assert all(s["setup"] == sizes["50"]["setup"] for s in sizes.values())

    files = {
        "proposal_spectral_siren_npe.md", "reports/technical_report.md", "PROJECT_STATUS.md",
        "reports/delivery_evidence.json", "Inference of Based on BHB Mass Spectrum.key",
        "configs/stage_a_2d.yaml", "configs/o4a_selection_calibrated.yaml", "configs/phase4_train.yaml",
        "configs/phase3_exp2_exp3.yaml", "configs/phase3_stage_c_v3.yaml", "configs/phase4_exp4_exp5_exp7.yaml",
        "results/checkpoints/stage_a/stage_a_hbi_benchmark_25.pkl",
        "results/checkpoints/stage_a/stage_a_deepsets_nsf.history.json",
        "results/checkpoints/stage_a/stage_a_summary_nsf.history.json",
        "results/phase1/m4_benchmark.json", "results/phase1/zmax_audit.json",
        "results/phase2/stage_a_metrics.json", "results/phase2/grid_refinement_audit.json",
        "results/phase3/stage_a_settransformer_metrics.json", "results/phase3/stage_b_metrics.json",
        "results/phase3_v3/stage_c_metrics.json", "results/phase3/exp3_metrics.json",
        "results/phase3_calibrated/stage_b_independent_confirmation.json",
        "results/phase3_calibrated/exp3_fresh_calibration.json",
        "results/phase3_calibrated/stage_c_calibrated_metrics.json",
        "results/phase3_calibrated/stage_c_hbi_refinement.json",
        "results/phase3_adaptive_calibration/stage_c_calibrated_metrics.json",
        "results/phase4/exp4_scaling.json", "results/phase4/exp5_systematics.json",
        "results/phase4_full/exp4_fixed_n.json", "results/phase4_full/exp4_recombination.json",
        "results/phase4_full/exp5_systematics.json", "results/phase4_full/exp7_joint_recovery.json",
        "results/logs/exp7_zmax_drift.log", "results/phase5/gwtc5_manifest.json",
        "results/phase5/gwtc5_domain_shift.json", "results/phase5/gwtc5_injection_audit.json",
        "results/phase5/gwtc5_event_pe_audit.json", "results/phase5/gwtc_literature_reference.json",
        "src/spectral_siren_npe/hbi.py", "src/spectral_siren_npe/noise.py",
        "src/spectral_siren_npe/cosmology.py", "src/spectral_siren_npe/models.py",
        "src/spectral_siren_npe/selection.py", "src/spectral_siren_npe/simulator.py",
        "src/spectral_siren_npe/populations.py", "src/spectral_siren_npe/calibration.py",
        "src/spectral_siren_npe/train.py", "src/spectral_siren_npe/hbi_mcmc.py",
        "src/spectral_siren_npe/recombination.py", "src/spectral_siren_npe/event_reweighting.py",
        *(f"scripts/{n}.py" for n in (
            "phase1_setup_and_exp1","phase2_stage_a_2d","phase3_common",
            "phase3_hbi_refinement","phase3_exp3_calibration","phase4_train_npe",
            "phase4_population_extensions","phase5_download_gwtc5","phase5_gwtc5_manifest",
            "phase5_gwtc5_audits","phase5_event_pe_audit","phase5_literature_reference")),
        *(s["path"] for s in precision["splits"].values()),
        precision["original_checkpoint"]["path"],
        *dataset_paths,
    }
    sources = []
    # Include the historical working-tree versions as well as tracked files.
    for name in sorted(files):
        path = ROOT / name
        with path.open("rb") as file:
            sha = hashlib.file_digest(file, "sha256").hexdigest()
        sources.append({"path": name, "sha256": sha, "bytes": path.stat().st_size})

    base = subprocess.check_output(["git", "rev-parse", args.research_base], cwd=ROOT, text=True).strip()
    write("source_manifest.json", {
        "historical_phase_2_commit": base, "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {k: meta.version(k) for k in ("numpy","scipy","torch","zuko","h5py","matplotlib","PyYAML","threadpoolctl")},
        "sources": sources,
        "data_hashes": "See gwtc5_reaudit.json for release-matched raw GWTC-5.0 and external replay MD5.",
        "git_scope": "Some source records are the pre-existing working tree or ignored local assets, identified by hash.",
    })
    timed = calibration["timing"]
    sbc = calibration["sbc_deepsets_nsf"]
    comp = calibration["hbi_comparison_deepsets_nsf"]
    statuses = {
        "validated": "Stage A 2D DeepSets on the declared simulation model and selected numerical reference",
        "preliminary": "Exp 1 detected distribution diagnostics, parts of high-D recalibration, astrophysical sensitivity, GWTC-5.0 domain-shift diagnosis",
        "failed_validation": "Stage A Summary mu_m rank test, 4D independent coverage, 10D original chains, Stage B direct N=100/300, N=300 recombination, Exp 7 redshift slice",
        "incomplete": "10D reference and complete all-model calibration, Exp 3 joint ablation gate, joint evolution, N=600/1000 direct runs and recombination, 12D propagation, public PE collection",
        "not_started": "Full real-catalog three-way fit and independent project observational H0 measurement",
    }
    write("final_metrics.json", {
        "scope": statuses["validated"],
        "stage_a_samples": {"test_catalogs": precision["n_catalogs"], "detections_per_catalog": precision["n_events_per_catalog"],
                            "fresh_draws_per_catalog": precision["draws_per_catalog"]},
        "h0_precision": precision["precision"], "rmse": precision["rmse_of_posterior_medians"],
        "rmse_bootstrap_ci95": precision["rmse_bootstrap_ci95"],
        "mean_error_bootstrap_ci95": precision["mean_signed_error_bootstrap_ci95"],
        "h0_precision_by_injected_H0": precision["by_injected_H0"],
        "calibration_original": {"ranks": sbc["sbc"], "marginals": {k: v["gates"] for k,v in sbc["marginal_coverage"].items()},
                                 "tarp": sbc["tarp"]["gates"]},
        "calibration_repeat_same_catalogs": precision["repeat_calibration_1000_draws_original_catalogs"],
        "benchmark_original": {k: v for k,v in comp.items() if k!="per_catalog"},
        "benchmark_repeat": {k: v for k,v in precision["benchmark"]["repeat_with_fresh_draws"].items() if k!="per_catalog"},
        "benchmark_extreme_test_ids": precision["benchmark"]["historical_extremes_by_test_id"],
        "worst_case_observed_catalog_structure": catalog_structure(precision),
        "outer_grid_refinement_max_relative_change": grid["overall_max_rel_err_finest"],
        "inner_refinement": {str(c["catalog_id"]): c["combined_0_to_final"] for c in inner["catalogs"]},
        "selection_quadrature_max_relative_changes": inner["max_relative_selection_change_successive"],
        "flow_box_check_max_abs_integral_error_120": precision["benchmark"]["max_abs_flow_integral_error"],
        "flow_box_check_max_abs_integral_error_481": max(abs(r["raw_density_481_cell_integral_after_box_mc_correction"]-1) for r in box),
        "timing": timed | {"training_sec": precision["original_checkpoint"]["training_sec"],
                           "per_call_ratio": 1000*timed["hbi_single_sec"]/timed["deepsets_5k_ms"]},
        "stage_b_confirmation_coverage": {k: r["sbc"]["coverage_pass_count"] for k,r in confirmations.items()},
        "sample_size_stage_b": sizes,
        "recombination_N300": {"coverage_pass_count": recombination["sbc"]["coverage_pass_count"],
                                "ess_below_100": recombination["importance_ess_lt_100"]},
        "gwtc5": {k: gw[k] for k in ("candidate_count", "pe_summary_event_count", "rehash_verified_joint_pe_files",
                                    "three_way_comparison_gate_pass", "domain_shift_recomputed")},
        "research_status": statuses,
    })


if __name__ == "__main__":
    main()
