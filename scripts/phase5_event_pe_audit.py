"""Validate the individual PE importance-sampling inputs without a catalog fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phase5_gwtc5_manifest import OUT_DIR, build_manifest, write_outputs
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.event_reweighting import DetectorFramePESamples
from spectral_siren_npe.populations import PowerLawPeakMassModel, RedshiftRateModel, STAGE_PRIORS


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = build_manifest()
    cosmo = CosmologyTable()
    rate = RedshiftRateModel(cosmo, z_max=6)
    mass = PowerLawPeakMassModel()
    records = {}
    for event in manifest["events"]:
        if not event["pe_samples_available"]:
            continue
        waveform = event["pe_summary"]["preferred_result_samples_key"]
        try:
            draws = DetectorFramePESamples.from_hdf5(ROOT / event["pe_samples_local_path"], waveform, cosmo)
            grid = {}
            for h0 in (40.0, 70.0, 120.0, 200.0):
                params = STAGE_PRIORS["stage_b"].to_param_dict([h0, 35.0, 3.4, 2.7])
                log_ev, ess = draws.relative_log_evidence(params, cosmo, mass, rate)
                grid[str(h0)] = {"relative_log_integral": log_ev if np.isfinite(log_ev) else None, "importance_ess": ess}
            records[event["gw_name"]] = {"waveform": waveform, "n_samples": len(draws.m1), "H0_importance_audit": grid}
            event["event_hbi_ready"] = True
            event["missing_items"] = []
        except (KeyError, ValueError) as exc:
            records[event["gw_name"]] = {"waveform": waveform, "error": str(exc)}
    manifest["counts"]["events_with_validated_pe_prior"] = sum(event["event_hbi_ready"] for event in manifest["events"])
    write_outputs(manifest)
    result = {"scope": "Per-event relative integral only with PE nuisance parameters held to the matched prior",
              "all_candidate_hbi_gate_pass": False,
              "n_verified_local_pe": manifest["counts"]["events_with_local_pe_samples"],
              "n_events_with_supported_pe_prior": manifest["counts"]["events_with_validated_pe_prior"],
              "events": records}
    (OUT_DIR / "gwtc5_event_pe_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
