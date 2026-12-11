"""Recompute the published GWTC-5.0 pure-spectral interval from released samples."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase5_download_gwtc5 import DATA_DIR, fetch, record_index
from phase5_gwtc5_manifest import OUT_DIR


REFERENCES = {
    "gwtc5_fullpop_spectral": {"record": "20378418", "paper": "arXiv:2605.27227v2, Appendix D Table 11",
        "files": {"icarogw": "icarogw_fullpop_spectral.json", "gwcosmo": "gwcosmo_fullpop_spectral.json"},
        "table": [56.8, 70.1, 85.2]},
    "gwtc4_plp_spectral": {"record": "16919645", "paper": "arXiv:2509.04348v2, Appendix D Table 7",
        "files": {"icarogw": "icarogw_spectral_LCDM_PLP.json", "gwcosmo": "gwcosmo_spectral_LCDM_PLP.json"},
        "table": [76.8, 112.7, 163.7]},
}


def interval(draws, weights=None):
    probabilities = [0.1585, 0.5, 0.8415]
    if weights is None:
        return np.quantile(draws, probabilities)
    order = np.argsort(draws)
    cdf = np.cumsum(weights[order]) - 0.5 * weights[order]
    return np.interp(probabilities, cdf / weights.sum(), draws[order])


def replay(spec):
    record = spec["record"]
    index = record_index(record)
    samples = {}
    provenance = {}
    for pipeline, filename in spec["files"].items():
        path = fetch(index[filename], DATA_DIR / "reference" / record)
        result = json.loads(path.read_text())
        draws = np.asarray(result["posterior"]["content"]["H0"])
        if draws.ndim != 1 or not np.all(np.isfinite(draws)):
            raise ValueError(f"Invalid published H0 posterior in {filename}")
        samples[pipeline] = draws
        provenance[pipeline] = {"file": filename, "checksum": index[filename]["checksum"],
                                "draws": len(draws), "q16_median_q84": interval(draws).tolist()}
    joined = np.concatenate(list(samples.values()))
    weights = np.concatenate([np.full(len(draws), 0.5 / len(draws)) for draws in samples.values()])
    reconstructed = interval(joined, weights)
    summary = {"paper": spec["paper"], "zenodo_record": record, "pipelines": provenance,
               "equal_pipeline_weight_interval": reconstructed.tolist(), "table_interval": spec["table"],
               "max_absolute_difference": float(np.max(abs(reconstructed - spec["table"])))}
    return summary, samples, joined, weights


def main():
    data = {"scope": "Published posterior replay with each author's original sample and population model",
            "replays": {}, "other_published_references": [
            {"paper": "arXiv:2509.03607v1 Table 1", "model": "Power Law + Peak / paired masses",
             "events": 152, "point": "MAP", "interval68_low_center_high": [45, 78, 171]},
            {"paper": "arXiv:2605.27227v2 abstract", "model": "FullPop-4.0 + DES-Y6 + GW170817",
             "events": 236, "point": "median", "interval68_low_center_high": [64.2, 71.7, 81.1]}],
            "raw_gwtc4_refit_performed": False}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    titles = ("GWTC-5.0 · FullPop-4.0", "GWTC-4.0 · Power Law + Peak")
    for ax, title, (key, spec) in zip(axes, titles, REFERENCES.items()):
        summary, samples, joined, weights = replay(spec)
        data["replays"][key] = summary
        bins = np.linspace(10, 200, 60)
        for pipeline, color in (("icarogw", "#27767f"), ("gwcosmo", "#be8545")):
            ax.hist(samples[pipeline], bins=bins, density=True, histtype="step", lw=1.6, color=color, label=pipeline)
        ax.hist(joined, bins=bins, weights=weights, density=True, histtype="step", lw=2.0, color="#183736", label="Equal pipeline mixture")
        lo, _, hi = summary["equal_pipeline_weight_interval"]
        ax.axvspan(lo, hi, color="#183736", alpha=0.10)
        ax.set(xlabel=r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]", title=title)
        print(key, summary["equal_pipeline_weight_interval"], flush=True)
    axes[0].set_ylabel("Posterior density")
    axes[0].legend(frameon=False, fontsize=8)
    (OUT_DIR / "gwtc_literature_reference.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gwtc5_published_spectral_reference.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
