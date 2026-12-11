"""Repair Stage C using frozen checkpoints and a fresh, sequestered SBC split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from phase3_common import load_or_generate_split, plot_coverage_grid, strip_ranks, wrap_npe_callables
from spectral_siren_npe.baselines import SummaryFlowNPE, SummaryFlowNPEEnsemble
from spectral_siren_npe.calibration import holm_rank_rejections, run_sbc_and_coverage
from spectral_siren_npe.features import extract_catalog_features
from spectral_siren_npe.latent_calibration import LatentGaussianNPE
from spectral_siren_npe.models import DeepSetsNPE, DeepSetsNPEEnsemble, SetTransformerNPE
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.selection import DetectorSNRModel


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase3_stage_c_v3.yaml"
MODELS = ("summary_nsf", "deepsets_nsf", "settransformer_nsf")
TEST_SEED = 3241
FIT_COUNT = 8000
VALIDATION_COUNT = 4000


def load_model(key, checkpoint, cfg, prior):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    params = {
        "low": prior.low, "high": prior.high, "cond_dim": cfg["cond_dim"],
        "transforms": cfg["transforms"], "bins": cfg["bins"],
        "flow_hidden": tuple(cfg["flow_hidden"]), "transform_mode": cfg["transform_mode"],
    }
    if key == "summary_nsf":
        model = SummaryFlowNPE(feat_dim=len(state["feat_mean"]), hidden_dim=cfg["hidden_dim"],
                               dropout=cfg["summary_dropout"], **params)
    elif key == "deepsets_nsf":
        model = DeepSetsNPE(hidden_dim=cfg["hidden_dim"], **params)
    else:
        model = SetTransformerNPE(d_model=cfg["st_d_model"], n_heads=cfg["st_n_heads"],
                                  n_inducing=cfg["st_n_inducing"], n_seeds=cfg["st_n_seeds"],
                                  n_isab=cfg["st_n_isab"], dropout=cfg["st_dropout"], **params)
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def log_scores(model, inputs, truth):
    values = []
    for first in range(0, len(truth), 128):
        xb = torch.from_numpy(inputs[first:first + 128])
        tb = torch.from_numpy(truth[first:first + 128])
        values.append(model.log_prob(tb, xb).numpy())
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true", help="Test conditional latent scale on an independent split")
    parser.add_argument("--stage-b", action="store_true", help="Recheck the 4D gate on an independent split")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage_b:
        stage_b_confirmation()
        return
    cfg = yaml.safe_load(CONFIG.read_text())
    prior = STAGE_PRIORS["stage_c"]
    base_dataset = ROOT / cfg["paths"]["dataset_dir"]
    base_checkpoints = ROOT / cfg["paths"]["checkpoint_dir"]
    variant = "phase3_adaptive_calibration" if args.adaptive else "phase3_calibrated"
    out = ROOT / "results" / variant
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ROOT / "results" / "checkpoints" / variant
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    test_theta, test_x = load_or_generate_split(
        ROOT / "results/datasets" / variant / "fresh_n150_sbc.h5", prior, 1000, 150,
        DetectorSNRModel.from_yaml(ROOT / cfg["calibrated_snr_yaml"]), ObservationNoiseKernel(),
        4.0, TEST_SEED + 50 * args.adaptive, 3, 250,
    )
    with h5py.File(base_dataset / "stage_c_n150_val.h5") as data:
        fit_x = data["x"][:FIT_COUNT]
        fit_theta = data["theta"][:FIT_COUNT]
        validation_x = data["x"][FIT_COUNT:FIT_COUNT + VALIDATION_COUNT]
        validation_theta = data["theta"][FIT_COUNT:FIT_COUNT + VALIDATION_COUNT]

    results = {
        "fresh_test_seed": TEST_SEED + 50 * args.adaptive, "fit_catalogs": FIT_COUNT,
        "selection_catalogs": VALIDATION_COUNT, "n_events": 150, "param_names": list(prior.free_names),
        "fit_split": "phase3_v3 validation, held out from weight optimization",
        "selection_rule": "Highest mean validation log density among declared latent models and the original flow",
        "models": {},
    }
    for key in MODELS:
        print(f"Stage C {key} starting", flush=True)
        checkpoint = base_checkpoints / f"stage_c_{key}.pt"
        model = load_model(key, checkpoint, cfg["stage_c"]["model"], prior)
        if key == "summary_nsf":
            x_fit, x_select, x_test = map(extract_catalog_features, (fit_x, validation_x, test_x))
        else:
            x_fit, x_select, x_test = fit_x, validation_x, test_x
        latent_data = LatentGaussianNPE.calibration_data(model, x_fit, fit_theta)
        candidates = {"original": model, "global_gaussian": LatentGaussianNPE.fit_latents(model, *latent_data, None),
                      "conditional_gaussian": LatentGaussianNPE.fit_latents(model, *latent_data, 0.1)}
        if args.adaptive:
            candidates["conditional_location_and_scale"] = LatentGaussianNPE.fit_latents(model, *latent_data, 0.1, 0.3)
        scores = {name: float(log_scores(candidate, x_select, validation_theta).mean())
                  for name, candidate in candidates.items()}
        if not np.isfinite(list(scores.values())).all():
            raise RuntimeError(f"Non-finite validation log score for {key}: {scores}")
        selected_name = max(scores, key=scores.get)
        selected = candidates[selected_name]
        record = {"validation_log_density": scores, "posterior": selected_name, "source_checkpoint": str(checkpoint.relative_to(ROOT))}
        if selected_name != "original":
            path = checkpoint_dir / f"{key}.pt"
            torch.save({name: value for name, value in selected.named_buffers(recurse=False)}, path)
            record["calibration_checkpoint"] = str(path.relative_to(ROOT))
        torch.manual_seed(3242)
        sample_fn, log_prob_fn = wrap_npe_callables(selected)
        sbc = run_sbc_and_coverage(sample_fn, log_prob_fn, x_test, test_theta,
                                   prior.free_names, prior.low, prior.high,
                                   n_post_samples=1536, batch_size=12, seed=3243)
        rejects = holm_rank_rejections(sbc["sbc"])
        record.update({"sbc": strip_ranks(sbc), "holm_rank_rejections": rejects,
                       "calibration_gate": sbc["all_coverage_gates_pass"] and not rejects})
        results["models"][key] = record
        print(f"Stage C {key}: {selected_name}, coverage {sbc['coverage_pass_count']}/33, rank rejections {len(rejects)}", flush=True)
        (out / "stage_c_calibrated_metrics.json").write_text(json.dumps(results, indent=2))
    calibration_pass = all(item["calibration_gate"] for item in results["models"].values())
    original = json.loads((ROOT / cfg["paths"]["output_dir"] / "stage_c_metrics.json").read_text())
    hbi = original["mcmc_hbi_diagnostics"]
    hbi_pass = hbi["min_mcmc_ess"] >= 400 and hbi["max_split_rhat"] <= 1.05
    results["quality_gate"] = {
        "all_model_calibration_pass": calibration_pass,
        "original_hbi_reference_converged": hbi_pass,
        "original_hbi_max_split_rhat": hbi["max_split_rhat"],
        "representation_comparison_allowed": calibration_pass and hbi_pass,
    }
    (out / "stage_c_calibrated_metrics.json").write_text(json.dumps(results, indent=2))
    curves = [(name, results["models"][key]["sbc"], color, marker)
              for key, name, color, marker in zip(MODELS, ("Summary+NSF", "DeepSets", "Set Transformer"),
                                                   ("tab:orange", "tab:blue", "tab:green"), ("o", "s", "^"))]
    plot_coverage_grid(curves, prior.free_names, "Stage C fresh SBC after latent calibration",
                       out / "stage_c_calibrated_coverage.png")


def stage_b_confirmation():
    cfg = yaml.safe_load((ROOT / "configs/phase3_exp2_exp3.yaml").read_text())
    model_cfg = cfg["stage_b"]["model"]
    prior = STAGE_PRIORS["stage_b"]
    checkpoint_dir = ROOT / cfg["paths"]["checkpoint_dir"]
    dataset = ROOT / "results/datasets/phase3_calibrated/confirm_stage_b_n150_sbc.h5"
    truth, data = load_or_generate_split(dataset, prior, 1000, 150,
        DetectorSNRModel.from_yaml(ROOT / cfg["calibrated_snr_yaml"]), ObservationNoiseKernel(), 4.0, 3251, 2, 250)
    members = {"summary_nsf": (SummaryFlowNPEEnsemble, "seed542"),
               "deepsets_nsf": (DeepSetsNPEEnsemble, "seed543"), "settransformer_nsf": (None, None)}
    out = ROOT / "results/phase3_calibrated"
    out.mkdir(parents=True, exist_ok=True)
    result = {"test_seed": 3251, "n_test": len(truth), "models": {}}
    path = out / "stage_b_independent_confirmation.json"
    for index, (key, (ensemble_type, seed_label)) in enumerate(members.items()):
        inputs = extract_catalog_features(data) if key == "summary_nsf" else data
        model = load_model(key, checkpoint_dir / f"stage_b_{key}.pt", model_cfg, prior)
        if ensemble_type is not None:
            other = load_model(key, checkpoint_dir / f"stage_b_{key}_{seed_label}.pt", model_cfg, prior)
            model = ensemble_type([model, other]).eval()
        torch.manual_seed(3260 + index)
        sample, score = wrap_npe_callables(model)
        sbc = run_sbc_and_coverage(sample, score, inputs, truth, prior.free_names, prior.low, prior.high,
                                   n_post_samples=1536, batch_size=12, seed=3270 + index)
        rejected = holm_rank_rejections(sbc["sbc"])
        gate = sbc["all_coverage_gates_pass"] and not rejected
        result["models"][key] = {"gate": gate, "rank_rejections": rejected, "sbc": strip_ranks(sbc)}
        print(f"Stage B {key}: {sbc['coverage_pass_count']}/15, {len(rejected)} adjusted rank departures", flush=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
    result["all_models_pass"] = all(row["gate"] for row in result["models"].values())
    path.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
