"""Direct fixed-N training and matched population experiments for Proposal Phase 4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from phase3_common import load_or_generate_split, strip_ranks, wrap_npe_callables
from phase3_stage_c_calibration import log_scores
from spectral_siren_npe.baselines import SummaryFlowNPE
from spectral_siren_npe.calibration import evaluate_calibration_draws, holm_rank_rejections, run_sbc_and_coverage
from spectral_siren_npe.features import FeatureStandardizer, extract_catalog_features
from spectral_siren_npe.latent_calibration import LatentGaussianNPE
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.recombination import recombine_summary_posteriors
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.train import NPETrainConfig, train_npe_model


ROOT = Path(__file__).resolve().parents[1]
SNR_CONFIG = ROOT / "configs/o4a_selection_calibrated.yaml"


def write_json(path, payload):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def catalog_features(catalogs):
    return np.concatenate([extract_catalog_features(catalogs[first:first + 512])
                           for first in range(0, len(catalogs), 512)])


def new_summary_model(prior, n_features, standardizer=None):
    return SummaryFlowNPE(feat_dim=n_features, low=prior.low, high=prior.high,
                          transforms=5, bins=8, transform_mode="probit", dropout=0.1,
                          feat_mean=None if standardizer is None else standardizer.mean,
                          feat_std=None if standardizer is None else standardizer.std)


def load_fixed_n_model(record, prior):
    path = ROOT / record["checkpoint"]
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    state = checkpoint["state_dict"]
    model = new_summary_model(prior, len(state["feat_mean"]))
    model.load_state_dict(state)
    if record["posterior"] != "original":
        parameters = torch.load(path.with_suffix(".calibration.pt"), weights_only=True, map_location="cpu")
        model = LatentGaussianNPE(model, **parameters)
    return model.eval()


def train_fixed_n(cfg, prior, snr, label, n_events, seed, *, z_max=4.0, evolution="none", cutoffs="none"):
    output = ROOT / cfg["output_dir"]
    dataset = ROOT / "results/datasets" / output.name
    checkpoints = ROOT / "results/checkpoints" / output.name
    sets = {}
    counts = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    for i, (split, count) in enumerate(counts.items()):
        theta, catalogs = load_or_generate_split(
            dataset / f"{label}_n{n_events}_{split}.h5", prior, count, n_events,
            snr, ObservationNoiseKernel(), z_max, seed + i, cfg["n_workers"], cfg["chunk_size"],
            evolution_mode=evolution, coevolve_cutoffs=cutoffs,
        )
        sets[split] = (theta, catalog_features(catalogs))
        if split != "test":
            del catalogs
    train_theta, train_input = sets["train"]
    val_theta, val_input = sets["val"]
    test_theta, test_input = sets["test"]
    standardizer = FeatureStandardizer().fit(train_input)
    torch.manual_seed(seed)
    model = new_summary_model(prior, train_input.shape[1], standardizer)
    path = checkpoints / f"{label}_n{n_events}.pt"
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["state_dict"]["head.low"].shape != model.head.low.shape:
            raise ValueError(f"Checkpoint parameter dimensionality does not match the prior for {label}")
        model.load_state_dict(checkpoint["state_dict"])
    else:
        print(f"{label} N={n_events}: training independently from scratch", flush=True)
        checkpoint = train_npe_model(model, train_input, train_theta, val_input, val_theta,
                                     NPETrainConfig(seed=seed, **cfg["training"]), path)
    model = model.eval()

    # A distinct simulation seed reserves data for post-training calibration.
    cal_theta, cal_raw = load_or_generate_split(
        dataset / f"{label}_n{n_events}_calibration.h5", prior, cfg["n_val"], n_events,
        snr, ObservationNoiseKernel(), z_max, seed + 3, cfg["n_workers"], cfg["chunk_size"],
        evolution_mode=evolution, coevolve_cutoffs=cutoffs,
    )
    cal_input = catalog_features(cal_raw)
    fit_count = len(cal_theta) * 3 // 4
    calibrated = LatentGaussianNPE.fit(model, cal_input[:fit_count], cal_theta[:fit_count], 0.1)
    scoring = {"original": model, "conditional_gaussian": calibrated}
    scores = {name: float(log_scores(candidate, cal_input[fit_count:], cal_theta[fit_count:]).mean())
              for name, candidate in scoring.items()}
    selected = max(scores, key=scores.get)
    model = scoring[selected]
    if selected != "original":
        correction = path.with_suffix(".calibration.pt")
        temporary = correction.with_suffix(".partial")
        torch.save(dict(model.named_buffers(recurse=False)), temporary)
        temporary.replace(correction)

    torch.manual_seed(seed + 4)
    sample_fn, lp_fn = wrap_npe_callables(model)
    sbc = run_sbc_and_coverage(sample_fn, lp_fn, test_input, test_theta, prior.free_names,
                               prior.low, prior.high, n_post_samples=cfg["n_post"], batch_size=16, seed=seed + 5)
    rank_failures = holm_rank_rejections(sbc["sbc"])
    stats = {
        "posterior": selected, "calibration_log_scores": scores, "prior": prior.name,
        "n_events": n_events, "z_max": z_max, "evolution_mode": evolution, "coevolve_cutoffs": cutoffs,
        "split_counts": dict(counts, calibration=len(cal_theta)), "test_seed": seed + 2,
        "training_seconds": checkpoint["elapsed_sec"], "checkpoint": str(path.relative_to(ROOT)),
        "sbc": strip_ranks(sbc), "holm_rank_rejections": rank_failures,
        "calibration_gate": sbc["all_coverage_gates_pass"] and not rank_failures,
    }
    print(f"{label} N={n_events}: {sbc['coverage_pass_count']}/{sbc['coverage_total_checks']} coverage checks, "
          f"{len(rank_failures)} SBC rank departures", flush=True)
    return stats, model, test_theta, catalogs


def evaluate_recombination(cfg, model, prior, observed, truth, n_events):
    ecfg = cfg["exp4"]
    size = ecfg["subset_size"]
    subsets = n_events // size
    features = catalog_features(observed.reshape(-1, size, observed.shape[-1]))
    features = features.reshape(len(observed), subsets, -1)
    torch.manual_seed(4860 + n_events)
    draws, energies, peaks = [], [], []
    started = monotonic()
    for first in range(0, len(truth), 5):
        samples, ess, max_weight = recombine_summary_posteriors(
            model, torch.from_numpy(features[first:first + 5]), cfg["n_post"], ecfg["n_importance"],
        )
        draws.append(samples.numpy())
        energies.append(ess.numpy())
        peaks.append(max_weight.numpy())
        if (first + 5) % 200 == 0:
            elapsed = monotonic() - started
            remaining = (len(truth) - first - 5) * elapsed / (first + 5)
            print(f"Recombination N={n_events}: {first + 5}/{len(truth)}, about {remaining:.0f}s remaining", flush=True)
    energies = np.concatenate(energies)
    peaks = np.concatenate(peaks)
    sbc = evaluate_calibration_draws(np.concatenate(draws), truth, prior.free_names,
                                     prior.low, prior.high, seed=4861 + n_events)
    rank_failures = holm_rank_rejections(sbc["sbc"])
    return {"subset_size": size, "n_subsets": subsets, "importance_draws": ecfg["n_importance"],
            "importance_ess_min": float(energies.min()), "importance_ess_median": float(np.median(energies)),
            "importance_ess_lt_100": int((energies < 100).sum()), "importance_max_weight": float(peaks.max()),
            "sbc": strip_ranks(sbc), "holm_rank_rejections": rank_failures,
            "calibration_gate": sbc["all_coverage_gates_pass"] and not rank_failures and bool(np.all(energies >= 100))}


def run_saved_recombination(cfg, output, n_events):
    prior = STAGE_PRIORS["stage_b"]
    direct = json.loads((output / "exp4_fixed_n.json").read_text())
    base = str(cfg["exp4"]["subset_size"])
    subset_model = load_fixed_n_model(direct["direct"][base], prior)
    dataset = ROOT / "results/datasets" / output.name
    evidence = output / "exp4_recombination.json"
    results = json.loads(evidence.read_text()) if evidence.is_file() else {}
    for n in n_events:
        if str(n) in results:
            print(f"Exp 4 N={n}: keeping completed recombination", flush=True)
            continue
        print(f"Exp 4 N={n}: recombining disjoint subcatalogs", flush=True)
        with h5py.File(dataset / f"exp4_n{n}_test.h5", "r") as handle:
            truth, observed = handle["theta"][:], handle["x"][:]
        results[str(n)] = evaluate_recombination(cfg, subset_model, prior, observed, truth, n)
        write_json(evidence, results)
        print(f"Exp 4 N={n}: recombination finished", flush=True)
    direct["recombination"] = results
    plot_exp4(direct, output / "exp4_direct_and_recombination.png")
    gate = direct.get("quality_gate", {})
    gate["subset_recombination_evaluated"] = set(results) == {
        str(n) for n in cfg["exp4"]["n_values"] if n > int(base)
    }
    gate["all_recombination_sbc_pass"] = gate["subset_recombination_evaluated"] and all(
        row["calibration_gate"] for row in results.values())
    write_json(output / "exp4_direct_and_recombination.json", direct | {"quality_gate": gate})


def plot_exp4(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, marker, data in (("Direct training", "o", results["direct"]),
                                 ("Subset recombination", "s", results["recombination"])):
        if not data:
            continue
        n = np.array(list(data), dtype=int)
        relative = [d["sbc"]["marginal_coverage"]["H0"]["std_over_median_median"] * 100 for d in data.values()]
        axes[0].loglog(n, relative, marker + "-", label=label)
        count = [d["sbc"]["coverage_pass_count"] for d in data.values()]
        axes[1].semilogx(n, count, marker + "-", label=label)
        if label == "Direct training":
            reference = relative[0] * np.sqrt(n[0] / n)
            axes[0].loglog(n, reference, "--", color="0.47", label=r"$N^{-1/2}$ reference")
    axes[0].axhline(100 * 1.87 / 70, ls="--", color="0.5", label="Nominal 3σ target at H₀=70")
    axes[0].axhline(100 * 1.55 / 70, ls=":", color="0.5", label="Including SH0ES error")
    axes[1].axhline(15, ls="--", color="0.5", label="All coverage checks pass")
    axes[0].set_ylabel(r"Median $\sigma_{H_0}/H_0$ (%)")
    axes[1].set_ylabel("Marginal and TARP coverage checks passed")
    for ax in axes:
        ax.set_xlabel("Detected events per catalog")
        ax.set_xticks([50, 100, 300, 600, 1000], labels=[50, 100, 300, 600, 1000])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp4(cfg, snr, output, direct_only):
    prior = STAGE_PRIORS["stage_b"]
    sizes = cfg["exp4"]["n_values"]
    metrics_path = output / "exp4_fixed_n.json"
    results = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {
        "direct": {}, "recombination": {}, "n_test_per_n": cfg["n_test"],
    }
    subset_model = None
    for n in sizes:
        if str(n) in results["direct"]:
            if n == cfg["exp4"]["subset_size"] and not direct_only:
                subset_model = load_fixed_n_model(results["direct"][str(n)], prior)
            if direct_only or n <= cfg["exp4"]["subset_size"] or str(n) in results["recombination"]:
                print(f"Exp 4 N={n}: reusing verified direct metrics", flush=True)
                continue
            dataset = ROOT / "results/datasets" / output.name / f"exp4_n{n}_test.h5"
            with h5py.File(dataset) as data:
                results["recombination"][str(n)] = evaluate_recombination(cfg, subset_model, prior, data["x"][:], data["theta"][:], n)
            write_json(metrics_path, results)
            continue
        record, model, truth, catalogs = train_fixed_n(cfg, prior, snr, "exp4", n, 4500 + 10 * sizes.index(n))
        results["direct"][str(n)] = record
        if n == cfg["exp4"]["subset_size"]:
            subset_model = model
        if n > cfg["exp4"]["subset_size"] and not direct_only:
            print(f"Exp 4 N={n}: recombining disjoint subcatalogs", flush=True)
            results["recombination"][str(n)] = evaluate_recombination(cfg, subset_model, prior, catalogs, truth, n)
        write_json(metrics_path, results)
    relative = [record["sbc"]["marginal_coverage"]["H0"]["std_over_median_median"]
                for record in results["direct"].values()]
    slope, intercept = np.polyfit(np.log(sizes), np.log(relative), 1)
    results["direct_scaling_fit"] = {"loglog_slope": float(slope), "loglog_intercept": float(intercept)}
    results["nominal_hubble_tension_targets"] = {str(target): {"h0_standard_deviation_target": target,
        "n1000_median_h0_standard_deviation": results["direct"][str(sizes[-1])]["sbc"]["marginal_coverage"]["H0"]["std_median"],
        "forecast_allowed": all(row["calibration_gate"] for row in results["direct"].values())}
        for target in (1.87, 1.55)}
    results["quality_gate"] = {
        "fixed_n_training_complete": True,
        "all_direct_sbc_pass": all(r["calibration_gate"] for r in results["direct"].values()),
        "subset_recombination_evaluated": len(results["recombination"]) == 3,
        "all_recombination_sbc_pass": len(results["recombination"]) == 3 and
        all(r["calibration_gate"] for r in results["recombination"].values()),
    }
    write_json(metrics_path, results)
    plot_exp4(results, output / "exp4_fixed_n.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase4_train.yaml")
    parser.add_argument("--direct-only", action="store_true", help="Run independent training before recombination")
    parser.add_argument("--workers", type=int, help="Override the number of simulation workers")
    parser.add_argument("--recombine", type=int, nargs="+", help="Recombine saved test splits after N=100 training")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.workers:
        cfg["n_workers"] = args.workers
    torch.set_num_threads(3)
    snr = DetectorSNRModel.from_yaml(SNR_CONFIG)
    output = ROOT / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    if args.recombine:
        run_saved_recombination(cfg, output, args.recombine)
    else:
        run_exp4(cfg, snr, output, args.direct_only)


if __name__ == "__main__":
    main()
