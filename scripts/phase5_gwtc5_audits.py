"""Run public GWTC-5.0 injection and domain-shift diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

from phase5_download_gwtc5 import DATA_DIR, INJECTION_FILES, record_index, verify_receipt
from phase5_gwtc5_manifest import OUT_DIR, build_manifest, write_outputs
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import PowerLawPeakMassModel, RedshiftRateModel, STAGE_PRIORS
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.simulator import CatalogSimulator


ROOT = Path(__file__).resolve().parents[1]
RUNS = {"O1": (1126051217, 1137254417), "O2": (1164556817, 1187733618),
        "O3a": (1238166018, 1253977218), "O3b": (1256655618, 1269363618),
        "O4a": (1368975618, 1389456018), "O4b": (1396969218, 1422118818)}
SCENARIOS = {"far_lt_1": 1.0, "far_lt_0_25": 0.25, "release_far_lt_2_per_day": 730.5}
H0_VALUES = (40.0, 70.0, 120.0, 200.0)
SPIN_MAX = 0.99
CARTESIAN_DRAW = "lnpdraw_mass1_source_mass2_source_redshift_spin1x_spin1y_spin1z_spin2x_spin2y_spin2z"
POLAR_FIELDS = ("lnpdraw_mass1_source", "lnpdraw_mass2_source_GIVEN_mass1_source", "lnpdraw_z") + tuple(
    f"lnpdraw_spin{body}_{name}" for body in (1, 2) for name in ("magnitude", "polar_angle", "azimuthal_angle")
)


def run_masks(chunk):
    gps = chunk["time_geocenter"]
    masks = {run: (gps >= first) & (gps < last) for run, (first, last) in RUNS.items()}
    return masks | {"outside_official_run_windows": ~np.logical_or.reduce(list(masks.values()))}


def spin_density(chunk, cartesian):
    pdf = np.ones(len(chunk))
    for body in (1, 2):
        if cartesian:
            spin2 = sum(chunk[f"spin{body}{direction}"] ** 2 for direction in "xyz")
            density = 1 / (4 * np.pi * SPIN_MAX * np.maximum(spin2, 1e-300))
            pdf *= np.where((spin2 > 0) & (spin2 <= SPIN_MAX ** 2), density, 0.0)
        else:
            spin = chunk[f"spin{body}_magnitude"]
            density = np.sin(chunk[f"spin{body}_polar_angle"]) / (4 * np.pi * SPIN_MAX)
            pdf *= np.where((spin >= 0) & (spin <= SPIN_MAX), density, 0.0)
    return pdf


def population_weight(chunk, cartesian, h0, cosmo, rate, mass_model):
    z_ref = chunk["redshift" if cartesian else "z"]
    distance = chunk["luminosity_distance"]
    z_grid = np.linspace(0, 6, 16001)
    d_grid = cosmo.d_L_em(z_grid, h0)
    z = np.interp(distance, d_grid, z_grid, right=np.nan)
    valid = np.isfinite(z)
    weights = np.zeros(len(chunk))
    if not np.any(valid):
        return weights
    rows, z = chunk[valid], z[valid]
    scaling = (1 + z_ref[valid]) / (1 + z)
    m1 = rows["mass1_source"] * scaling
    q = rows["mass2_source"] / rows["mass1_source"]
    params = STAGE_PRIORS["stage_b"].to_param_dict([h0, 35.0, 3.4, 2.7])
    mass_keys = ("alpha", "m_min", "m_max", "lambda_peak", "mu_m", "sigma_m", "delta_m", "beta_q")
    mass = mass_model.pdf_m1_q(m1, q, **{key: params[key] for key in mass_keys}) / m1
    # The distance derivative is provided in the public injection coordinates.
    derivative = rows["dluminosity_distance_dredshift"]
    jacobian = scaling ** 2 * derivative / cosmo.ddL_em_dz(z, h0)
    ln_draw = rows[CARTESIAN_DRAW] if cartesian else sum(rows[key] for key in POLAR_FIELDS)
    weights[valid] = (mass * rate.pdf(z, 0.315, 2.7) * spin_density(rows, cartesian) * jacobian
                      * rows["weights"] * np.exp(-ln_draw))
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Bad injection weights under the declared population")
    return weights


def audit_injections(key, path):
    cartesian = key == "sensitivity_o1234ab"
    cosmo = CosmologyTable()
    rate, mass_model = RedshiftRateModel(cosmo, z_max=6), PowerLawPeakMassModel()
    total = {}
    with h5py.File(path) as handle:
        events = handle["events"]
        total_generated = float(handle.attrs["total_generated"])
        time_seconds = float(handle.attrs["total_analysis_time"])
        searches = [name.decode() if isinstance(name, bytes) else str(name) for name in handle.attrs["searches"]]
        far_fields = [f"{name}_far" for name in searches if f"{name}_far" in events.dtype.names]
        n_rows = len(events)
        for first in range(0, n_rows, 65536):
            chunk = events[first:first + 65536]
            masks = run_masks(chunk)
            fars = np.minimum.reduce([np.where(np.isfinite(chunk[f]), chunk[f], np.inf) for f in far_fields])
            snr = chunk["semianalytic_observed_phase_maximized_snr_net"] if cartesian else np.zeros(len(chunk))
            supported = (fars < max(SCENARIOS.values())) | (snr > 10)
            weights = {h0: population_weight(chunk[supported], cartesian, h0, cosmo, rate, mass_model)
                       for h0 in H0_VALUES}
            for run, mask in masks.items():
                eligible = snr > 10 if run in ("O1", "O2") else None
                for scenario, limit in SCENARIOS.items():
                    selected = mask & (eligible if eligible is not None else (fars < limit))
                    cell = total.setdefault((run, scenario), [0, 0, np.zeros(len(H0_VALUES)), np.zeros(len(H0_VALUES))])
                    cell[0] += int(mask.sum())
                    cell[1] += int(selected.sum())
                    for i, h0 in enumerate(H0_VALUES):
                        w = weights[h0][selected[supported]]
                        cell[2][i] += w.sum(dtype=np.float64)
                        cell[3][i] += np.dot(w, w)

    result = {"total_generated": total_generated, "total_analysis_time_seconds": time_seconds,
              "n_rows": n_rows,
              "searches": searches, "by_period": {}}
    for (run, scenario), (count, selected, sum_w, sum_w_sq) in total.items():
        if not count:
            continue
        result["by_period"].setdefault(run, {})[scenario] = {
            "released_rows": count, "recovered_rows": selected,
            "criterion": "semianalytic network SNR > 10" if run in ("O1", "O2") else f"minimum FAR < {SCENARIOS[scenario]} per year",
            "h0_audit": {str(h0): {"mixture_pdet_contribution": float(w / total_generated),
                                   "importance_ess": float(w ** 2 / sq) if sq else 0.0}
                         for h0, w, sq in zip(H0_VALUES, sum_w, sum_w_sq)},
        }
    return result


def pe_summary_features(event):
    summary = event["pe_summary"]["pe_summary"]
    dist = summary["luminosity_distance_median"]
    low = dist - summary["luminosity_distance_lower"]
    high = dist + summary["luminosity_distance_upper"]
    return [np.log(summary["chirp_mass_source_median"] * (1 + summary["redshift_median"])),
            summary["mass_2_source_median"] / summary["mass_1_source_median"], np.log(dist),
            (np.log(high) - np.log(low)) / 3.2897072539]


def plot_candidate_availability(manifest):
    events = manifest["events"]
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.9))
    labels = ("All candidates", "FAR < 1 / yr", "FAR < 0.25 / yr")
    selections = (events, [r for r in events if r["selection_scenarios"]["far_lt_1_per_year"]],
                  [r for r in events if r["selection_scenarios"]["far_lt_0_25_per_year"]])
    for i, rows in enumerate(selections):
        total = len(rows)
        pe = sum(row["pe_summary_available"] for row in rows)
        axes[0].barh(i - 0.16, total, height=0.29, color="#91b7ab", label="Search candidates" if i == 0 else None)
        axes[0].barh(i + 0.16, pe, height=0.29, color="#126761", label="With PE summaries" if i == 0 else None)
        axes[0].text(total * 1.06, i - 0.16, f"{total:,}", va="center", fontsize=8)
        axes[0].text(pe * 1.06, i + 0.16, f"{pe:,}", va="center", fontsize=8)
    axes[0].set(yticks=np.arange(len(labels)), yticklabels=labels, xscale="log", xlim=(75, 4000), ylim=(2.53, -1.07))
    axes[0].set_xlabel("Candidate count (log scale)")
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=False)
    for name, color in (("BBH", "#126761"), ("Terrestrial", "#b34a34")):
        x = sorted(row["far_per_year"] for row in events if row["candidate_type"] == name)
        axes[1].step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, label=f"{name} maximum probability class")
    for value in (0.25, 1.0):
        axes[1].axvline(value, color="0.6", ls="--", lw=1)
    axes[1].set(xscale="symlog", xlabel="Search FAR [yr⁻¹] · symlog", ylabel="Cumulative fraction", ylim=(0, 1))
    axes[1].legend(loc="upper left", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gwtc5_candidate_completeness.png", dpi=180)
    plt.close(fig)


def domain_audit(manifest):
    public = [row for row in manifest["events"] if row["pe_summary_available"]]
    observed = np.asarray([pe_summary_features(row) for row in public])
    if not np.isfinite(observed).all():
        raise ValueError("Invalid PE summary proxies")
    snr = DetectorSNRModel.from_yaml(ROOT / "configs/o4a_selection_calibrated.yaml")
    params = STAGE_PRIORS["stage_b"].to_param_dict([70, 35, 3.4, 2.7])
    sim = CatalogSimulator(CosmologyTable(), snr, ObservationNoiseKernel(), z_max=6)
    rng = np.random.default_rng(5063)
    synthetic = np.stack([sim.simulate_catalog(params, len(observed), rng=rng) for _ in range(300)])
    labels = ("ln detector-frame chirp mass", "mass ratio q", "ln luminosity distance", "ln-distance uncertainty")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    result = {"n_catalogs_simulated": len(synthetic), "n_pe_summary_events": len(observed),
              "n_all_candidates": len(manifest["events"]), "seed": 5063,
              "scope": "PE-summary proxies versus fixed-fiducial O4a-calibrated simulated observations with z_max=6",
              "pe_proxies": ["source chirp-mass median times one plus redshift median", "ratio of source mass medians",
                             "log of distance median in Mpc", "central 90% log-distance width divided by 3.2897072539"],
              "features": {}}
    for j, (label, ax) in enumerate(zip(labels, axes.flat)):
        obs, sims = observed[:, j], synthetic[:, :, j]
        ref = sims[:150].ravel()
        simulated_medians = np.median(sims, axis=1)
        obs_median = np.median(obs)
        shifted = wasserstein_distance(obs, ref)
        null = np.array([wasserstein_distance(row, ref) for row in sims[150:]])
        result["features"][label] = {"observed_median": float(obs_median),
                                     "simulated_median": float(np.median(simulated_medians)),
                                     "observed_wasserstein": float(shifted),
                                     "simulated_wasserstein_95th_percentile": float(np.quantile(null, 0.95)),
                                     "observed_above_95th_percentile": bool(shifted > np.quantile(null, 0.95))}
        grid = np.linspace(min(obs.min(), ref.min()), max(obs.max(), ref.max()), 180)
        curves = np.stack([np.searchsorted(np.sort(row), grid, side="right") / len(row) for row in sims])
        lo, med, hi = np.quantile(curves, [0.025, 0.5, 0.975], axis=0)
        ax.fill_between(grid, lo, hi, color="#7bb6cc", alpha=0.36, label="95% simulated catalogs")
        ax.plot(grid, med, color="#176080", label="Fixed-fiducial simulation")
        ax.step(grid, np.searchsorted(np.sort(obs), grid, side="right") / len(obs), where="post",
                color="#b34a34", label="GWTC-5.0 PE summaries")
        ax.set(xlabel=label, ylabel="Cumulative fraction", ylim=(0, 1))
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gwtc5_domain_shift.png", dpi=180)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-only", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest()
    if not (OUT_DIR / "gwtc5_event_pe_audit.json").exists():
        write_outputs(manifest)
    plot_candidate_availability(manifest)
    domain = domain_audit(manifest)
    (OUT_DIR / "gwtc5_domain_shift.json").write_text(json.dumps(domain, indent=2, allow_nan=False))
    if args.domain_only:
        return
    result = {"population": "Stage B fiducial masses and redshift rate with independent isotropic spins of uniform magnitude < 0.99",
              "z_max": 6, "sources": {}, "selection_matches_all_candidate_likelihood": False}
    for key, name in INJECTION_FILES.items():
        path = DATA_DIR / "injections" / name
        metadata = record_index(key)[name]
        if not verify_receipt(path, metadata):
            print(f"Awaiting verified file {name}", flush=True)
            continue
        print(f"Reading {name}", flush=True)
        result["sources"][key] = audit_injections(key, path) | {"checksum": metadata["checksum"]}
        (OUT_DIR / "gwtc5_injection_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
