"""Independent deterministic-likelihood checks with defensive importance sampling."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from scipy.special import logsumexp

from phase3_common import select_benchmark_indices_box
from phase3_stage_c_calibration import CONFIG, ROOT, load_model
from phase4_train_npe import catalog_features, load_fixed_n_model, write_json
from spectral_siren_npe.calibration import compare_npe_vs_mcmc_hbi
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi_mcmc import MCMCHBI, _summarize_posterior_samples
from spectral_siren_npe.latent_calibration import LatentGaussianNPE
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.recombination import recombine_summary_posteriors
from spectral_siren_npe.selection import DetectorSNRModel


def stage_c_inputs(catalog, prior):
    cfg = yaml.safe_load(CONFIG.read_text())
    corrections = ROOT / "results/phase3_calibrated/stage_c_calibrated_metrics.json"
    records = json.loads(corrections.read_text())["models"]
    models_and_inputs = []
    for key in ("summary_nsf", "deepsets_nsf", "settransformer_nsf"):
        path = ROOT / cfg["paths"]["checkpoint_dir"] / f"stage_c_{key}.pt"
        model = load_model(key, path, cfg["stage_c"]["model"], prior)
        correction = records.get(key, {}).get("calibration_checkpoint")
        if correction:
            latent = torch.load(ROOT / correction, weights_only=True, map_location="cpu")
            model = LatentGaussianNPE(model, **latent).eval()
        inputs = catalog_features(catalog[None]) if key == "summary_nsf" else catalog[None]
        models_and_inputs.append((model, torch.from_numpy(inputs)))
    return models_and_inputs


def importance_draws(engine, precomp, models_and_inputs, count, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    prior = engine.prior
    n_prior = max(1, count // 10)
    allocation = [len(split) for split in np.array_split(np.arange(count - n_prior), len(models_and_inputs))]
    draws = [prior.sample(rng, n_prior)]
    for (model, x), size in zip(models_and_inputs, allocation):
        draws.append(model.sample_posterior(x, size)[0][0].numpy())
    proposals = np.concatenate(draws)
    queries = torch.as_tensor(proposals[:, None], dtype=torch.float32)
    log_p = prior.log_prior(proposals)
    components = [log_p + np.log(n_prior / count)]
    for (model, x), n_component in zip(models_and_inputs, allocation):
        terms = [model.log_prob(chunk, x).reshape(-1).numpy() for chunk in queries.split(256)]
        components.append(np.concatenate(terms) + np.log(n_component / count))
    log_q = logsumexp(components, axis=0)
    likelihood = np.asarray([engine.log_likelihood_and_ess(theta, precomp, return_ess=False)[0]
                             for theta in proposals])
    log_w = likelihood + log_p - log_q
    normalizer = logsumexp(log_w)
    if not np.isfinite(normalizer):
        raise ValueError("The likelihood has no finite weight on the defensive importance proposals")
    weights = np.exp(log_w - normalizer)
    ess = float(1 / np.dot(weights, weights))
    # One offset gives repeatable stratified draws without sampling the same weight noise again.
    points = (np.arange(count) + rng.random(count)) / count
    idx = np.minimum(np.searchsorted(weights.cumsum(), points), count - 1)
    posterior = proposals[idx]
    return {"samples": posterior, "summary": _summarize_posterior_samples(posterior, prior.free_names),
            "ess": ess, "max_weight": float(weights.max())}


def handle_task(task):
    phase, i, catalog, count, record, subset_record = task
    torch.set_num_threads(1)
    prior = STAGE_PRIORS["stage_c" if phase == "stage_c" else "stage_b"]
    snr = DetectorSNRModel.from_yaml(ROOT / "configs/o4a_selection_calibrated.yaml")
    engine = MCMCHBI(CosmologyTable(), snr, ObservationNoiseKernel(), prior=prior, z_max=4.0)
    if phase == "stage_c":
        proposals = stage_c_inputs(catalog, prior)
    else:
        proposals = [(load_fixed_n_model(record, prior), torch.from_numpy(catalog_features(catalog[None])))]
    precomp = engine.precompute_event_nodes(catalog)
    first = importance_draws(engine, precomp, proposals, count, 5710 + 2 * i)
    print(f"{phase} catalog {i}, N={len(catalog)} first repeat ESS {first['ess']:.0f}", flush=True)
    second = importance_draws(engine, precomp, proposals, count, 5711 + 2 * i)
    repeat = compare_npe_vs_mcmc_hbi([first], [second["samples"]], prior.free_names)
    reference_comparisons = []
    for j, (model, inputs) in enumerate(proposals):
        torch.manual_seed(5820 + j)
        sample = model.sample_posterior(inputs, 3000)[0][0].numpy()
        result = compare_npe_vs_mcmc_hbi([first], [sample], prior.free_names)
        reference_comparisons.append(result["mean_w1_sigma"])
    subset_comparison = None
    if subset_record is not None:
        subset = load_fixed_n_model(subset_record, prior)
        features = catalog_features(catalog.reshape(-1, 100, catalog.shape[-1]))
        torch.manual_seed(5830 + i)
        recombined, ess, _ = recombine_summary_posteriors(subset, torch.from_numpy(features[None]), 3000, count)
        result = compare_npe_vs_mcmc_hbi([first], [recombined[0].numpy()], prior.free_names)
        subset_comparison = {"importance_ess": float(ess[0]), "w1_sigma": result["mean_w1_sigma"]}
    print(f"{phase} catalog {i}, N={len(catalog)} ESS {first['ess']:.0f}, {second['ess']:.0f}", flush=True)
    return {"index": i, "n_events": len(catalog), "ess": [first["ess"], second["ess"]],
            "max_weight": max(first["max_weight"], second["max_weight"]),
            "summary": first["summary"], "repeat_w1_sigma": repeat["mean_w1_sigma"],
            "posterior_w1_sigma": reference_comparisons, "recombination_vs_hbi": subset_comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage_c", "exp4"))
    parser.add_argument("--n", type=int, nargs="+", default=[300, 600, 1000])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--draws", type=int, default=4096)
    args = parser.parse_args()
    tasks = []
    if args.phase == "stage_c":
        prior = STAGE_PRIORS["stage_c"]
        output = ROOT / "results/phase3_calibrated/stage_c_hbi_refinement.json"
        dataset = ROOT / "results/datasets/phase3_v3/stage_c_n150_test_sbc.h5"
        with h5py.File(dataset, "r") as handle:
            indices, _, _ = select_benchmark_indices_box(handle["theta"][:], prior.low, prior.high, 5, 3)
            tasks.extend((args.phase, i, handle["x"][i], args.draws, None, None) for i in indices)
    else:
        output = ROOT / "results/phase4_full/exp4_hbi_refinement.json"
        direct = json.loads((output.parent / "exp4_fixed_n.json").read_text())["direct"]
        for n_events in args.n:
            dataset = ROOT / f"results/datasets/phase4_full/exp4_n{n_events}_test.h5"
            with h5py.File(dataset, "r") as handle:
                tasks.append((args.phase, n_events, handle["x"][0], args.draws, direct[str(n_events)], direct["100"]))

    previous = json.loads(output.read_text()) if output.exists() else {}
    if previous.get("draws_per_repeat") == args.draws:
        keep = [row for row in previous["catalogs"]
                if args.phase == "stage_c" or row.get("recombination_vs_hbi") is not None]
    else:
        keep = []
    rows = keep
    tasks = [task for task in tasks if task[1] not in {row["index"] for row in rows}]
    result = {"integration": "deterministic boundary-aligned Gauss-Legendre likelihood and selection",
              "sampling": "NPE proposal mixture with 10% uniform prior, two independent importance runs",
              "draws_per_repeat": args.draws, "expected_catalogs": len(tasks) + len(rows), "catalogs": rows}
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(handle_task, tasks):
                rows.append(row)
                write_json(output, result)
    result["numerical_diagnostics"] = {"min_ess": min(min(row["ess"]) for row in rows),
        "max_repeat_w1_sigma": max(max(row["repeat_w1_sigma"].values()) for row in rows)}
    write_json(output, result)


if __name__ == "__main__":
    main()
