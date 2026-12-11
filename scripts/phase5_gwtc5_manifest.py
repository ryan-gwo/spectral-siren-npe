"""Audit every GWTC-5.0 search candidate against the official PE and injection releases."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from phase5_download_gwtc5 import (
    DATA_DIR,
    INJECTION_FILES,
    PE_SUMMARY_FILE,
    RECORDS,
    SEARCH_FILE,
    record_index,
    verify_receipt,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase5"
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
O4B_START_GPS = 1396969218
JOINT_FIELDS = {"mass_1", "mass_2", "luminosity_distance"}
PREFERRED_WAVEFORMS = (
    "C00:IMRPhenomXPHM-SpinTaylor", "C00:IMRPhenomXPNR", "C00:SEOBNRv5PHM", "C00:Mixed",
)


def decode(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def row_dict(row):
    return {name: decode(row[name]) for name in row.dtype.names}


def preferred_pe_rows(rows):
    by_event = {}
    for row in rows:
        item = row_dict(row)
        by_event.setdefault(item["gw_name"], []).append(item)
    preferred = {}
    for name, items in by_event.items():
        chosen = next((item for token in PREFERRED_WAVEFORMS for item in items
                       if item["result_samples_key"] == token), items[0])
        preferred[name] = {
            "summary_rows": len(items),
            "result_labels": sorted(item["result_label"] for item in items),
            "result_samples_keys": sorted(item["result_samples_key"] for item in items),
            "preferred_result_label": chosen["result_label"],
            "preferred_result_samples_key": chosen["result_samples_key"],
            "result_file_name": chosen["result_file_name"],
            "superevent_id": chosen["superevent_id"],
            "pe_summary": {key: val for key, val in chosen.items() if key.endswith(("_median", "_lower", "_upper"))},
        }
    return preferred


def inspect_joint_pe(path, sample_key):
    with h5py.File(path, "r") as handle:
        group = handle.get(sample_key)
        if not isinstance(group, h5py.Group) or "posterior_samples" not in group:
            return {"error": "preferred_waveform_posterior_group_missing"}
        samples = group["posterior_samples"]
        names = set(samples.dtype.names or ())
        return {"n_joint_samples": len(samples), "missing_joint_columns": sorted(JOINT_FIELDS - names),
                "analytic_prior_metadata": "priors/analytic" in group,
                "sample_log_prior_column": "log_prior" in names}


def build_manifest():
    indexes = {key: record_index(key) for key in RECORDS}
    search_path, summary_path = DATA_DIR / SEARCH_FILE, DATA_DIR / PE_SUMMARY_FILE
    local_files = {}
    for key, path, item in (
        ("search_summary", search_path, indexes["candidate"][SEARCH_FILE]),
        ("pe_summary", summary_path, indexes["pe_part1"][PE_SUMMARY_FILE]),
    ):
        if not verify_receipt(path, item):
            raise ValueError(f"Download and verify {path.name} first")
        local_files[key] = {"path": str(path.relative_to(ROOT)), "bytes": item["size"], "checksum": item["checksum"]}

    with h5py.File(search_path, "r") as handle:
        search_rows = handle["search_summary"][:]
    with h5py.File(summary_path, "r") as handle:
        pe_rows = handle["summary_info"][:]
    pe_by_event = preferred_pe_rows(pe_rows)
    pe_files = indexes["pe_part1"] | indexes["pe_part2"]

    candidates = []
    for raw in search_rows:
        row = row_dict(raw)
        name = row["gw_name"]
        probs = {key: row["p_" + key] for key in ("BBH", "BNS", "NSBH", "Terrestrial")}
        candidate_type = max(probs, key=probs.get)
        far = row["far"] * SECONDS_PER_YEAR
        pe = pe_by_event.get(name)
        file_name = pe["result_file_name"] if pe else None
        file = pe_files.get(file_name)
        path = DATA_DIR / "pe" / file_name if file_name else None
        available = file is not None and verify_receipt(path, file)
        joint = inspect_joint_pe(path, pe["preferred_result_samples_key"]) if available else None
        if pe is None:
            missing = ["no_public_joint_pe_in_candidate_release"]
        elif not available:
            missing = ["checksum_verified_local_per_event_pe"]
        elif joint.get("missing_joint_columns") or joint.get("error") or joint["n_joint_samples"] == 0:
            missing = ["usable_detector_frame_joint_samples"]
        else:
            missing = ["validated_pe_prior_in_detector_frame_coordinates"]
        candidates.append({
            "gw_name": name, "superevent_id": row["superevent_id"], "gps_time": row["gps_time"],
            "observing_period": "O4b" if row["gps_time"] >= O4B_START_GPS else "pre_O4b_engineering",
            "search_chirp_mass": row["mchirp"], "far_per_year": far, "snr": row["snr"],
            "pipeline": row["pipeline"], "pipelines": row["pipelines"], "instruments": row["instruments"],
            "dq_status": row["dq_status"], "candidate_type": candidate_type,
            "classification_probabilities": probs, "p_bbh": probs["BBH"], "p_astro": 1 - probs["Terrestrial"],
            "selection_scenarios": {"far_lt_1_per_year": far < 1, "far_lt_0_25_per_year": far < 0.25},
            "pe_summary_available": pe is not None, "pe_summary": pe,
            "pe_result_file_name": file_name, "pe_result_file_size_bytes": file["size"] if file else None,
            "pe_result_file_checksum": file["checksum"] if file else None,
            "pe_result_file_url": file["links"]["self"] if file else None,
            "pe_samples_local_path": str(path.relative_to(ROOT)) if available else None,
            "pe_samples_available": available, "pe_joint_file_audit": joint, "event_hbi_ready": False,
            "missing_items": missing,
        })

    names = {row["gw_name"] for row in candidates}
    if len(names) != len(candidates):
        raise ValueError("Search-summary GW names must be unique")
    pe_summaries = sum(row["pe_summary_available"] for row in candidates)
    pe_local = sum(row["pe_samples_available"] for row in candidates)
    injection_files = {}
    for key, filename in INJECTION_FILES.items():
        item = indexes[key][filename]
        path = DATA_DIR / "injections" / filename
        injection_files[key] = {"path": str(path.relative_to(ROOT)), "bytes": item["size"],
                                "checksum": item["checksum"], "verified": verify_receipt(path, item)}
    injections_verified = all(item["verified"] for item in injection_files.values())
    local_files["injections"] = injection_files
    scenarios = {scenario: sum(row["selection_scenarios"][scenario] for row in candidates)
                 for scenario in ("far_lt_1_per_year", "far_lt_0_25_per_year")}
    blockers = ["public_joint_pe_absent_for_part_of_all_candidate_sample",
                "no_background_likelihood_for_all_candidate_sample",
                "validated_pe_prior_and_selection_for_same_sample"]
    if pe_local < pe_summaries:
        blockers.append("pending_download_of_some_public_joint_pe")
    if not injections_verified:
        blockers.append("pending_official_sensitivity_download")
    public_files = {name: {"size_bytes": item["size"], "checksum": item["checksum"], "url": item["links"]["self"]}
                    for name, item in pe_files.items() if name.endswith(".hdf5") and name != PE_SUMMARY_FILE}
    return {
        "schema_version": 2,
        "dataset": "GWTC-5.0",
        "release_variant": "GWOSC version 9, results-paper release",
        "candidate_observing_periods": ["pre_O4b_engineering", "O4b"],
        "cumulative_sensitivity_coverage": ["O1", "O2", "O3", "O4a", "O4b"],
        "target_sample_policy": "all_candidates",
        "source_records": {key: {"record": value, "landing_url": f"https://zenodo.org/records/{value}"}
                           for key, value in RECORDS.items()},
        "public_event_files": public_files,
        "local_files": local_files,
        "counts": {
            "candidate_events": len(candidates), "candidate_types": dict(Counter(row["candidate_type"] for row in candidates)),
            "selection_scenarios": scenarios, "pe_summary_rows": len(pe_rows),
            "events_by_observing_period": dict(Counter(row["observing_period"] for row in candidates)),
            "events_with_pe_summary": pe_summaries, "events_with_local_pe_samples": pe_local,
            "events_missing_pe_summary": len(candidates) - pe_summaries,
            "events_missing_local_pe_samples_among_pe_summary": pe_summaries - pe_local,
            "pe_summary_events_outside_candidate_table": sorted(set(pe_by_event) - names),
        },
        "gate_status": {
            "candidate_manifest_complete": True,
            "official_injection_files_verified": injections_verified,
            "event_hbi_gate_pass": False,
            "three_way_comparison_gate_pass": False,
            "blocking_items": blockers,
        },
        "events": candidates,
    }


def write_outputs(manifest):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gwtc5_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    fields = [
        "gw_name", "superevent_id", "observing_period", "gps_time", "candidate_type",
        "p_bbh", "p_astro", "far_per_year", "snr", "pipeline", "pipelines", "instruments",
        "far_lt_1_per_year", "far_lt_0_25_per_year", "pe_summary_available", "pe_samples_available",
        "event_hbi_ready", "pe_result_file_name", "pe_result_file_size_bytes",
        "pe_result_file_checksum", "pe_result_file_url", "missing_items",
    ]
    with (OUT_DIR / "gwtc5_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for event in manifest["events"]:
            data = event | event["selection_scenarios"]
            row = {key: data[key] for key in fields}
            row["missing_items"] = " | ".join(event["missing_items"])
            writer.writerow(row)
    counts = manifest["counts"]
    gate = manifest["gate_status"]
    lines = [
        "# GWTC-5.0 data audit",
        "",
        "The published candidate table covers O4b and its preceding engineering period. The cumulative sensitivity release includes O1 through O4b.",
        "",
        f"- Search candidates in the manifest **{counts['candidate_events']}**.",
        f"- Candidates with PE summaries **{counts['events_with_pe_summary']}**.",
        f"- Candidates with checksum-verified joint PE files **{counts['events_with_local_pe_samples']}**.",
        f"- Candidates without released PE summaries **{counts['events_missing_pe_summary']}**.",
        f"- Both official injection files verified **{gate['official_injection_files_verified']}**.",
        "",
        "The target includes every published search candidate. FAR below 1 and 0.25 yr⁻¹ define sensitivity audits.",
        "",
        "The public PE subset covers a different event selection. An all-candidate analysis requires joint data and a signal-plus-background likelihood matched to that selection. The HBI and three-way gates are closed.",
        "",
        "## Source records",
        "",
    ]
    lines.extend(f"- {key} ({value['landing_url']})" for key, value in manifest["source_records"].items())
    (OUT_DIR / "gwtc5_data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    manifest = build_manifest()
    write_outputs(manifest)
    print(json.dumps({key: manifest[key] for key in ("counts", "gate_status")}, indent=2))
