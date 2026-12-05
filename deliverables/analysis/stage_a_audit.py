"""Audit Stage A inputs and recompute posterior summaries on the unchanged test split."""

from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import pickle
from time import perf_counter

import h5py
import numpy as np
import torch
import yaml

from spectral_siren_npe.calibration import compare_npe_vs_hbi_2d, evaluate_calibration_draws
from spectral_siren_npe.models import DeepSetsNPE
from spectral_siren_npe.populations import STAGE_PRIORS


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "deliverables/validation"
CONFIG = ROOT / "configs/stage_a_2d.yaml"
RNG_SEED = 120705
N_SAMPLES = 8192
PROBS = [0.05, 0.16, 0.25, 0.50, 0.75, 0.84, 0.95]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(cfg):
    prior = STAGE_PRIORS["stage_a"]
    checkpoint = ROOT / cfg["checkpoint_dir"] / "stage_a_deepsets_nsf.pt"
    training = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = training["state_dict"]
    m = cfg["model"]
    model = DeepSetsNPE(prior.low, prior.high, hidden_dim=m["hidden_dim"], cond_dim=m["cond_dim"],
                        transforms=m["transforms"], bins=m["bins"], flow_hidden=tuple(m["flow_hidden"]))
    # Legacy Stage A linear head did not contain these two derived buffers.
    state.setdefault("head.span", state["head.high"] - state["head.low"])
    state.setdefault("head.log_span_sum", torch.log(state["head.span"]).sum())
    model.load_state_dict(state, strict=True)
    np.testing.assert_array_equal(model.head.low.numpy(), prior.low)
    np.testing.assert_array_equal(model.head.high.numpy(), prior.high)
    return model.eval(), checkpoint, training


def split_audit(cfg, model):
    subsets = {}
    hashes = {}
    for split in ("train", "val", "test_sbc"):
        path = ROOT / cfg["dataset_dir"] / f"stage_a_n150_{split}.h5"
        with h5py.File(path) as file:
            truth, catalogs = file["theta"][:], file["x"][:]
            count, events = cfg["datasets"]["n_" + split], cfg["n_events"]
            assert truth.shape == (count, 2) and catalogs.shape == (count, events, 4)
            assert int(file.attrs["seed"]) == cfg["datasets"]["seed_" + split]
            assert float(file.attrs["z_max"]) == cfg["z_max"]
            assert json.loads(file.attrs["free_names"]) == ["H0", "mu_m"]
            assert json.loads(file.attrs["fixed_params"]) == dict(STAGE_PRIORS["stage_a"].fixed_params)
            assert np.isfinite(truth).all() and np.isfinite(catalogs).all()
            assert ((truth >= model.head.low.numpy()) & (truth <= model.head.high.numpy())).all()
            assert ((catalogs[..., 1] > 0) & (catalogs[..., 1] <= 1)).all()
            hashes[split] = {hashlib.sha256(row.tobytes()).digest() for row in catalogs}
            subsets[split] = {
                "path": str(path.relative_to(ROOT)), "sha256": digest(path),
                "n_catalogs": count, "n_events": events, "simulation_seed": int(file.attrs["seed"]),
                "unique_catalogs": len(hashes[split]), "z_max": float(file.attrs["z_max"]),
            }
            assert len(hashes[split]) == count
        if split == "train":
            # Match the original Phase 2 float32 reductions, including their order.
            for ref, saved, name in (
                (catalogs.mean(axis=(0, 1)), model.x_mean.numpy(), "x_mean_max_abs_delta"),
                (catalogs.std(axis=(0, 1)), model.x_std.numpy(), "x_std_max_abs_delta"),
            ):
                np.testing.assert_allclose(ref, saved, rtol=5e-6, atol=5e-7)
                subsets[split][name] = float(np.max(np.abs(ref - saved)))
            del catalogs
    overlap = {a+"_"+b: len(hashes[a] & hashes[b]) for a, b in combinations(subsets, 2)}
    assert not any(overlap.values())
    return subsets, overlap, truth, catalogs


def summarize(values, bootstrap):
    index = list(map(str, PROBS))
    result = dict(zip(index, np.quantile(values, PROBS).tolist()))
    result["mean"] = float(np.mean(values))
    result["median_bootstrap_ci95"] = np.quantile(np.median(values[bootstrap], axis=1), [.025, .975]).tolist()
    return result


def discrete_kl(draws, low, high, bins):
    edges = np.linspace(low, high, bins + 1)
    masses = np.stack([np.histogram(row, edges)[0] for row in draws]) / draws.shape[1]
    return np.sum(masses * np.log(np.maximum(masses * bins, 1e-300)), axis=1)


def prior_mass_integral(h, p):
    return np.trapezoid(p, h)


@torch.inference_mode()
def sample_test(model, x, draws):
    samples = []
    z_values = []
    times = []
    for start in range(0, len(x), 24):
        xb = torch.from_numpy(x[start:start+24])
        begin = perf_counter()
        s, z_box = model.sample_posterior(xb, n_samples=draws, n_z_mc=4096)
        times.append(perf_counter() - begin)
        samples.append(s.numpy())
        z_values.append(z_box.numpy())
        if start % 240 == 0:
            print(f"Posterior draws for {min(start + 24, len(x))}/{len(x)} catalogs", flush=True)
    return np.concatenate(samples), np.concatenate(z_values), times


@torch.inference_mode()
def evaluate_benchmark(model, cfg, truth, x, samples, historical, scratch):
    checkpoint_dir = ROOT / cfg["checkpoint_dir"]
    with (checkpoint_dir / "stage_a_hbi_benchmark_25.pkl").open("rb") as stream:
        cache = pickle.load(stream)  # local project-generated numerical cache
    edge = (truth[:, 0] < 47) | (truth[:, 0] > 113) | (truth[:, 1] < 27.5) | (truth[:, 1] > 42.5)
    ids = [*np.flatnonzero(~edge)[:20].tolist(), *np.flatnonzero(edge)[:5].tolist()]
    assert ids == cache["bench_indices"] == historical["bench_global_indices"]
    hbi = cache["hbi_results"]
    assert len(hbi) == 25 and tuple(cache["grid"]) == (120, 120)
    h, mu = hbi[0]["H0_grid"], hbi[0]["mu_grid"]
    assert (h[0], h[-1], mu[0], mu[-1]) == (40, 120, 25, 45)
    hh, mm = np.meshgrid(h, mu, indexing="ij")
    query = torch.from_numpy(np.stack([hh.ravel(), mm.ravel()], axis=-1).astype(np.float32))[:, None]
    base, npe, norm_rows = [], [], []
    old_rows = historical["hbi_comparison_deepsets_nsf"]["per_catalog"]
    diagnostics = []
    for i, index in enumerate(ids):
        ref, old = hbi[i], old_rows[i]
        assert i == old["idx"]
        np.testing.assert_allclose([old["hbi_H0_med"], old["hbi_H0_w68"]],
                                   [ref["summary"]["H0"]["median"], ref["summary"]["H0"]["width68"]])
        p = ref["post_pdf"]
        assert abs(prior_mass_integral(h, np.trapezoid(p, mu, axis=1)) - 1) < 1e-12
        xb = torch.from_numpy(x[index:index+1])
        context = model.encode(xb)
        taken = torch.cat((query[:, 0], torch.tensor([[39., 35.], [80., 46.]])))[:, None]
        logs = torch.cat([model.head.log_prob_box(part, context, z_box=torch.ones(1))
                          for part in taken.split(1024)]).numpy().ravel()
        assert np.isneginf(logs[-2:]).all() and np.isfinite(logs[:-2]).all()
        raw = np.exp(logs[:-2].astype(np.float64)).reshape(hh.shape)
        z_gl = float(prior_mass_integral(h, np.trapezoid(raw, mu, axis=1)))
        z_mc = float(model.head.estimate_z_box(context, n_mc=32768).item())
        p_npe = raw / z_gl
        base.append(p)
        npe.append(p_npe)
        norm_rows.append({"catalog_id": index, "grid_box_mass": z_gl, "mc_box_mass": z_mc,
                          "integral_after_mc_box_correction": z_gl / z_mc})
        marg = ref["marginal_H0"]
        sd = ref["summary"]["H0"]["std"]
        mean = ref["summary"]["H0"]["mean"]
        h_mu_mean = ref["summary"]["mu_m"]["mean"]
        cross = prior_mass_integral(h, np.trapezoid((hh-mean)*(mm-h_mu_mean)*p, mu, axis=1))
        skew = prior_mass_integral(h, ((h-mean)/sd)**3*marg)
        med_distance = min(old["hbi_H0_med"] - h[0], h[-1] - old["hbi_H0_med"])
        diagnostics.append({
            **old, "catalog_id": index, "boundary_stratum": bool(edge[index]),
            "theta_injected": truth[index].tolist(), "hbi_H0_sd": sd,
            "pearson_H0_mu_hbi": float(cross / (sd*ref["summary"]["mu_m"]["std"])),
            "H0_marginal_skew_hbi": float(skew), "H0_median_to_box_edge_in_hbi_sd": med_distance/sd,
            "signed_median_error": float(old["npe_H0_med"] - old["hbi_H0_med"]),
            "signed_median_error_over_hbi_sd": float((old["npe_H0_med"] - old["hbi_H0_med"])/sd),
            "signed_width68_error": float(old["npe_H0_w68"] - old["hbi_H0_w68"]),
            "relative_width68_error": float(old["npe_H0_w68"] / old["hbi_H0_w68"] - 1),
            "event_median_log_mc_q_log_dl_sigma": np.median(x[index], axis=0).tolist(),
            "event_iqr_log_mc_q_log_dl_sigma": np.subtract(*np.quantile(x[index], [.75, .25], axis=0)).tolist(),
            "n_q_below_0p3": int(np.sum(x[index, :, 1] < 0.3)),
            "hbi_marginal_KL_nats": float(prior_mass_integral(h, marg*np.log(np.maximum(marg*80, 1e-300)))),
            "npe_grid_marginal_KL_nats": float(prior_mass_integral(h, np.trapezoid(p_npe, mu, axis=1)
                                   * np.log(np.maximum(np.trapezoid(p_npe, mu, axis=1)*80, 1e-300)))),
        })
    np.savez_compressed(scratch / "benchmark_densities.npz",
                        ids=ids, truth=truth[ids], h=h, mu=mu, hbi=base, npe=npe)
    extremes = {key: max(diagnostics, key=lambda row: abs(row[key]))["catalog_id"]
                for key in ("w1_H0_sigma", "signed_median_error", "signed_median_error_over_hbi_sd",
                            "signed_width68_error", "relative_width68_error")}
    repeated = compare_npe_vs_hbi_2d(hbi, list(samples[ids, :4000]), npe)
    return {
        "ids": ids, "n_prior_edge": 5, "historical_extremes_by_test_id": extremes,
        "historical_case_diagnostics": diagnostics,
        "original_timing_cache_sec": float(cache["hbi_single_sec"]),
        "original_timing_hbi_calls_sec": [float(r["elapsed_sec"]) for r in hbi[:2]],
        "repeat_with_fresh_draws": repeated, "flow_normalization_checks": norm_rows,
        "max_abs_flow_integral_error": max(abs(row["integral_after_mc_box_correction"] - 1) for row in norm_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    old = read_json(ROOT / "results/phase2/stage_a_metrics.json")
    torch.set_num_threads(2)
    torch.manual_seed(RNG_SEED)
    model, checkpoint, training = load_model(cfg)
    splits, overlap, truth, x = split_audit(cfg, model)
    draw_path = args.scratch / "stage_a_draws.npz"
    if draw_path.exists():
        with np.load(draw_path) as data:
            samples, z_box, times = [data[k] for k in ("samples", "z_box", "times")]
            if "torch_rng_state" in data:
                torch.set_rng_state(torch.from_numpy(data["torch_rng_state"]))
    else:
        samples, z_box, times = sample_test(model, x, N_SAMPLES)
        np.savez_compressed(draw_path, samples=samples, z_box=z_box, times=times,
                            torch_rng_state=torch.get_rng_state().numpy())
    lo, hi = model.head.low.numpy(), model.head.high.numpy()
    assert np.isfinite(samples).all() and ((samples >= lo) & (samples <= hi)).all()
    assert samples.shape == (len(x), N_SAMPLES, 2)
    edge_draw_count = int(np.any((samples == lo) | (samples == hi), axis=-1).sum())
    # Independent posterior-sampling repeat on exactly the same catalogs and gate levels.
    repeated = {k: v for k, v in evaluate_calibration_draws(
        samples[:, :1000, :], truth, ("H0", "mu_m"), lo, hi, seed=502,
    ).items() if k != "ranks"}
    h0 = samples[:, :, 0].astype(np.float64)
    q05, q16, med, q84, q95 = np.quantile(h0, [.05, .16, .50, .84, .95], axis=1)
    sd = h0.std(axis=1, ddof=1)
    errors = med - truth[:, 0]
    lt, ut = float(lo[0]), float(hi[0])
    prior_std = (ut-lt) / np.sqrt(12)
    metrics = {
        "posterior_median": med, "posterior_sd": sd,
        "width68": q84-q16, "width90": q95-q05, "signed_error": errors,
        "absolute_error": np.abs(errors), "fractional_sd_over_median": sd/med,
        "fractional_sd_over_truth": sd/truth[:, 0],
        "relative_error_signed_over_truth": errors/truth[:, 0],
        "relative_error_absolute_over_truth": np.abs(errors)/truth[:, 0],
        "standardized_median_error": errors/sd,
        "prior_std_reduction": 1-sd/prior_std,
        "KL_40bin_nats": discrete_kl(h0, lt, ut, 40),
    }
    with (OUT / "stage_a_catalog_precision.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["catalog_id", "H0_truth", "mu_truth", "H0_q05", "H0_q16", "H0_q84", "H0_q95", *metrics])
        for i, row in enumerate(zip(truth[:,0], truth[:,1], q05, q16, q84, q95, *metrics.values())):
            writer.writerow([i, *[f"{v:.9g}" for v in row]])
    boot = np.random.default_rng(120706).integers(0, len(h0), (2500, len(h0)))
    bench = evaluate_benchmark(model, cfg, truth, x, samples, old, args.scratch)
    kl_bins = {str(n): float(np.median(discrete_kl(h0, lt, ut, n))) for n in (20, 40, 80)}
    rmse = np.sqrt(np.mean(errors**2))
    by_truth = []
    for a, b in ((40, 60), (60, 80), (80, 100), (100, 120)):
        mask = (truth[:, 0] >= a) & (truth[:, 0] < b)
        by_truth.append({"truth_range": [a, b], "n": int(mask.sum()),
                         "mean_bias": float(errors[mask].mean()),
                         "median_posterior_sd": float(np.median(sd[mask])),
                         "median_fractional_sd_over_median": float(np.median((sd/med)[mask]))})
    out = {
        "n_catalogs": len(x), "n_events_per_catalog": cfg["n_events"],
        "posterior_seed": RNG_SEED, "draws_per_catalog": N_SAMPLES, "splits": splits,
        "exact_catalog_hash_overlap": overlap,
        "original_checkpoint": {"path": str(checkpoint.relative_to(ROOT)), "sha256": digest(checkpoint),
                                "best_epoch": int(training["best_epoch"]),
                                "training_sec": float(training["elapsed_sec"]),
                                "parameter_count": sum(p.numel() for p in model.parameters())},
        "prior_H0": {"low": lt, "high": ut, "sd": prior_std},
        "precision": {k: summarize(v, boot) for k, v in metrics.items()},
        "median_discrete_KL_by_bin_count_nats": kl_bins,
        "rmse_of_posterior_medians": float(rmse),
        "rmse_bootstrap_ci95": np.quantile(np.sqrt(np.mean(errors[boot]**2, axis=1)), [.025,.975]).tolist(),
        "mean_signed_error_bootstrap_ci95": np.quantile(errors[boot].mean(axis=1), [.025,.975]).tolist(),
        "by_injected_H0": by_truth, "benchmark": bench,
        "historical_timing": old["timing"], "repeat_inference_batched_total_sec": float(np.sum(times)),
        "repeat_calibration_1000_draws_original_catalogs": repeated,
        "posterior_bounds": {"min_box_mc_mass": float(z_box.min()), "max_box_mc_mass": float(z_box.max()),
                             "n_sample_pairs_on_exact_box_face": edge_draw_count},
        "definitions": {
            "units_H0": "km s^-1 Mpc^-1",
            "interval": "Equal-tailed; reported width is the full interval",
            "precision_quantiles": "Across catalogs; bootstrap interval uses 2500 catalog resamples",
            "KL_40bin_nats": "KL of 40 equal-width empirical bin masses relative to uniform prior bin masses",
            "fractional_sd_over_median": "Posterior SD divided by the posterior median",
            "fractional_sd_over_truth": "Posterior SD divided by the injected H0",
        },
    }
    write_json(OUT / "stage_a_precision.json", out)
    print(f"H0 fractional SD median {np.median(sd/med):.5f}; median width68 {np.median(q84-q16):.5f}")


if __name__ == "__main__":
    main()
