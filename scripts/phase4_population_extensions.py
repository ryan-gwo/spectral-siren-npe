"""Exp 5 controlled misspecification and Exp 7 joint simulated recovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from phase3_stage_c_calibration import load_model
from phase4_train_npe import ROOT, SNR_CONFIG, catalog_features, load_fixed_n_model, train_fixed_n, write_json
from spectral_siren_npe.baselines import SummaryFlowNPEEnsemble
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS, make_prior
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.simulator import CatalogSimulator


def stage_b_summary():
    cfg = yaml.safe_load((ROOT / "configs/phase3_exp2_exp3.yaml").read_text())
    path = ROOT / cfg["paths"]["checkpoint_dir"]
    prior = STAGE_PRIORS["stage_b"]
    models = [load_model("summary_nsf", path / filename, cfg["stage_b"]["model"], prior) for filename in
              ("stage_b_summary_nsf.pt", "stage_b_summary_nsf_seed542.pt")]
    return SummaryFlowNPEEnsemble(models).eval()


def draw_for_catalogs(model, events, seed, n_post):
    torch.manual_seed(seed)
    features = catalog_features(events)
    return np.concatenate([model.sample_posterior(torch.from_numpy(features[first:first + 16]), n_post)[0].numpy()
                           for first in range(0, len(features), 16)])


def h0_bias(samples, true_h0):
    h0 = samples[:, :, 0]
    median = np.median(h0, axis=1)
    std = np.std(h0, axis=1)
    normalized = (median - true_h0) / std
    return {"median_bias": float(np.median(median - true_h0)), "median_sd": float(np.median(std)),
            "median_standardized_bias": float(np.median(normalized)),
            "mean_standardized_bias": float(normalized.mean()),
            "mean_standardized_bias_se": float(normalized.std(ddof=1) / np.sqrt(len(normalized)))}


def plot_systematics(results, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for method, color in (("fixed_static", "#225e84"), ("free_static", "#d78035"), ("free_evolving", "#50884e")):
        for scenario, linestyle in (("bounded_fixed", "-"), ("bounded_coevolving", "--"), ("linear_fixed", ":")):
            rows = [row for row in results["evolution"] if row["truth_model"] == scenario and method in row["methods"]]
            values = [row["methods"][method]["mean_standardized_bias"] for row in rows]
            errors = [row["methods"][method]["mean_standardized_bias_se"] for row in rows]
            if rows:
                axes[0].errorbar([row["gamma_z"] for row in rows], values, yerr=errors, color=color,
                                 marker="o", ls=linestyle, label=f"{method.replace('_', ' ')} / {scenario.replace('_', ' ')}")
    axes[0].axhline(0, color="0.5", lw=1)
    axes[0].legend(fontsize=6.5)
    axes[0].set(xlabel=r"Injected $\gamma_z$ [$M_\odot$]", ylabel=r"Mean $H_0$ shift / posterior SD")
    labels = [key.replace("_", " ") for key in results["shape_mismatch"]]
    bias = [row["mean_standardized_bias"] for row in results["shape_mismatch"].values()]
    error = [row["mean_standardized_bias_se"] for row in results["shape_mismatch"].values()]
    axes[1].barh(labels, bias, xerr=error, color=["#225e84", "#d78035", "#50884e"])
    axes[1].axvline(0, color="0.5", lw=1)
    axes[1].set(xlabel=r"Mean $H_0$ shift / posterior SD")
    fig.tight_layout()
    fig.savefig(output / "exp5_systematics.png", dpi=190)
    plt.close(fig)


def run_exp5(cfg, snr, output):
    cosmo = CosmologyTable()
    noise = ObservationNoiseKernel()
    stage_b, cutoffs, no_peak = (STAGE_PRIORS[key] for key in ("stage_b", "stage_b_cutoffs", "pure_pl_fixed"))
    bounds = {name: (lo, hi) for name, lo, hi in zip(cutoffs.free_names, cutoffs.low, cutoffs.high)}
    evolving = make_prior("exp5_bounded_evolution", bounds | {"gamma_z": (-4.0, 4.0)})
    n_events = cfg["exp5"]["n_events"]
    n_fiducial = cfg["exp5"]["n_fiducial"]
    fixed = stage_b_summary()
    results = {"n_events": n_events, "n_fiducial_per_case": n_fiducial,
               "validation": {}, "evolution": [], "shape_mismatch": {}}
    path = output / "exp5_systematics.json"
    if path.is_file():
        results["validation"] = json.loads(path.read_text())["validation"]
    models = {}
    for label, prior, evol in (("free_static", cutoffs, "none"), ("free_evolving", evolving, "bounded"),
                               ("no_peak", no_peak, "none")):
        if label in results["validation"]:
            record = results["validation"][label]
            model = load_fixed_n_model(record, prior)
        else:
            record, model, _, _ = train_fixed_n(cfg, prior, snr, f"exp5_{label}", n_events,
                                                 4900 + 10 * len(models), evolution=evol)
        models[label] = model
        results["validation"][label] = record
        write_json(output / "exp5_systematics.json", results)

    rng = np.random.default_rng(4951)
    base = stage_b.to_param_dict([70, 35, 3.4, 2.7])
    joint_example = None
    for scenario, evolution, coevolve in (("bounded_fixed", "bounded", "none"),
                                          ("bounded_coevolving", "bounded", "multiplicative"),
                                          ("linear_fixed", "linear", "none")):
        sim = CatalogSimulator(cosmo, snr, noise, z_max=4, evolution_mode=evolution, coevolve_cutoffs=coevolve)
        for gamma in cfg["exp5"]["gamma_values"]:
            raw = np.stack([sim.simulate_catalog(base | {"gamma_z": gamma}, n_events, rng=rng) for _ in range(n_fiducial)])
            methods = {"fixed_static": fixed, "free_static": models["free_static"]}
            if scenario == "bounded_fixed":
                methods["free_evolving"] = models["free_evolving"]
            row = {"gamma_z": gamma, "truth_model": scenario, "methods": {}}
            for idx, (key, model) in enumerate(methods.items()):
                samples = draw_for_catalogs(model, raw, 4952 + idx, cfg["n_post"])
                row["methods"][key] = h0_bias(samples, base["H0"])
                if key == "free_evolving":
                    h0_std = np.std(samples[:, :, 0], axis=1)
                    static_width = row["methods"]["free_static"]["median_sd"]
                    row["methods"][key]["median_recovered_gamma"] = float(np.median(np.median(samples[:, :, -1], axis=1)))
                    row["methods"][key]["h0_sd_ratio_to_free_static"] = float(np.median(h0_std) / static_width)
                    if gamma == max(cfg["exp5"]["gamma_values"]):
                        joint_example = samples[0]
            results["evolution"].append(row)

    truth_parameters = {
        "same single peak": ("pl_peak", base, fixed),
        "double peak fit with single peak": ("bpl_2p", base | {"alpha1": 1.5, "alpha2": 4.5, "m_break": 30.0,
            "lambda1": 0.08, "lambda2": 0.12, "mu1": 10.0, "mu2": 35.0, "sigma1": 2.0, "sigma2": 4.0}, fixed),
        "single peak fit with no peak": ("pl_peak", base, models["no_peak"]),
    }
    rng_seed = 4960
    for name, (mass_model, params, model) in truth_parameters.items():
        sim = CatalogSimulator(cosmo, snr, noise, z_max=4, mass_model_name=mass_model)
        # The single-peak truth is shared across its two inference models.
        rng = np.random.default_rng(rng_seed)
        raw = np.stack([sim.simulate_catalog(params, n_events, rng=rng) for _ in range(n_fiducial)])
        samples = draw_for_catalogs(model, raw, 4961, cfg["n_post"])
        results["shape_mismatch"][name] = h0_bias(samples, base["H0"])
    gates = {key: value["calibration_gate"] for key, value in results["validation"].items()}
    results["quality_gate"] = {"matched_models": gates, "bias_audits_generated": True,
                               "joint_evolution_allowed": gates["free_evolving"]}
    write_json(output / "exp5_systematics.json", results)
    plot_systematics(results, output)
    if gates["free_evolving"]:
        fig, ax = plt.subplots(figsize=(6, 4.4))
        ax.hexbin(joint_example[:, 0], joint_example[:, -1], gridsize=32, cmap="Blues", mincnt=1)
        ax.scatter([70], [max(cfg["exp5"]["gamma_values"])], c="#b34937", marker="+", s=70, label="Injected truth")
        ax.set(xlabel=r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]", ylabel=r"$\gamma_z$ [$M_\odot$]")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "exp5_joint_evolution.png", dpi=190)
        plt.close(fig)


def run_exp7(cfg, snr, output):
    prior = STAGE_PRIORS["exp7_modified_gw"]
    audited_file = ROOT / "results/phase3_calibrated/stage_c_calibrated_metrics.json"
    stage_c_gate = audited_file.is_file() and json.loads(audited_file.read_text()).get(
        "quality_gate", {}).get("representation_comparison_allowed", False)
    result = {"stage_c_representation_gate": stage_c_gate, "n_propagation_fixed": 1.91,
              "z_max": 8.0, "simulation": {}, "real_catalog_hbi_allowed": False}
    path = output / "exp7_joint_recovery.json"
    if path.is_file():
        result["simulation"] = json.loads(path.read_text())["simulation"]
    example = None
    for i, n_events in enumerate(cfg["exp7"]["n_values"]):
        if str(n_events) in result["simulation"]:
            continue
        record, _, _, _ = train_fixed_n(cfg, prior, snr, "exp7_12d", n_events, 5100 + 10 * i, z_max=8.0)
        widths = record["sbc"]["marginal_coverage"]
        record["median_sd_xi0"] = widths["xi0"]["std_median"]
        result["simulation"][str(n_events)] = record
        write_json(output / "exp7_joint_recovery.json", result)
    zmax_record = output / "exp7_zmax_drift.json"
    tail_gate = zmax_record.is_file() and all(row["tolerance_pass"] for row in json.loads(zmax_record.read_text())["slices"].values())
    result["zmax_posterior_slice_gate"] = tail_gate
    result["official_joint_forecast_allowed"] = stage_c_gate and tail_gate and all(
        row["calibration_gate"] for row in result["simulation"].values())
    if result["official_joint_forecast_allowed"]:
        n_events = cfg["exp7"]["n_values"][-1]
        record = result["simulation"][str(n_events)]
        model = load_fixed_n_model(record, prior)
        dataset = ROOT / "results/datasets" / output.name / f"exp7_12d_n{n_events}_test.h5"
        with h5py.File(dataset) as data:
            example = (data["theta"][0], draw_for_catalogs(model, data["x"][:1], 5175, 5000)[0])
    write_json(output / "exp7_joint_recovery.json", result)

    n = list(result["simulation"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4))
    axes[0].plot(n, [row["sbc"]["coverage_pass_count"] for row in result["simulation"].values()], "o-", color="#225e84")
    axes[0].axhline(39, ls="--", color="0.5")
    axes[0].set(xlabel="Detected events", ylabel="12D coverage checks passed")
    axes[1].plot(n, [row["median_sd_xi0"] for row in result["simulation"].values()], "o-", color="#d78035")
    axes[1].set(xlabel="Detected events", ylabel=r"Median estimated $\sigma_{\Xi_0}$")
    if not result["official_joint_forecast_allowed"]:
        fig.suptitle("Simulation diagnostic · joint forecast gate closed", fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "exp7_12d_diagnostics.png", dpi=190)
    plt.close(fig)
    if example is not None:
        truth, draws = example
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4))
        for idx, label, ax in zip((-2, -1), (r"$\Omega_m$", r"$\Xi_0$"), axes):
            ax.hexbin(draws[:, 0], draws[:, idx], gridsize=32, cmap="Blues", mincnt=1)
            ax.scatter([truth[0]], [truth[idx]], c="#b34937", marker="+", s=70)
            ax.set(xlabel=r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]", ylabel=label)
        fig.tight_layout()
        fig.savefig(output / "exp7_joint_simulation.png", dpi=190)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("exp5", "exp7"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase4_train.yaml")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text()) | {"n_workers": args.workers}
    torch.set_num_threads(2)
    output = ROOT / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    snr = DetectorSNRModel.from_yaml(SNR_CONFIG)
    if args.experiment == "exp5":
        run_exp5(cfg, snr, output)
    else:
        run_exp7(cfg, snr, output)


if __name__ == "__main__":
    main()
