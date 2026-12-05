"""Recheck local GWTC-5.0 hashes, availability, injection counts and domain shift."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import phase5_gwtc5_audits as audits
from phase5_gwtc5_manifest import row_dict, preferred_pe_rows, O4B_START_GPS, SECONDS_PER_YEAR
from phase5_literature_reference import interval

OUT = ROOT / "deliverables/validation"
DATA = ROOT / "data/lvk/gwtc5/gwosc_v9"
RESULT = ROOT / "results/phase5"


def read(path):
    return json.loads(path.read_text())


def file_check(path, expected_size, checksum, require_receipt=True):
    stat = path.stat()
    if stat.st_size != expected_size:
        raise ValueError(f"{path.name} has a different size")
    if require_receipt:
        rec = read(path.parent / ".checksums" / (path.name + ".json"))
        assert rec == {"checksum": checksum, "size": expected_size, "mtime_ns": stat.st_mtime_ns}
    with path.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
    assert checksum == "md5:" + md5, f"Checksum mismatch for {path.name}"
    return {"path": str(path.relative_to(ROOT)), "bytes": stat.st_size, "md5": md5}


def replay_public_posteriors(published):
    replays = {}
    for label, release in published["replays"].items():
        values, weights, receipts = [], [], []
        record = release["zenodo_record"]
        for group in release["pipelines"].values():
            path = DATA / "reference" / record / group["file"]
            receipt = read(path.parent / ".checksums" / (path.name + ".json"))
            receipts.append(file_check(path, receipt["size"], group["checksum"]))
            draws = np.asarray(read(path)["posterior"]["content"]["H0"])
            assert draws.shape == (group["draws"],) and np.isfinite(draws).all()
            np.testing.assert_allclose(interval(draws), group["q16_median_q84"], atol=1e-9)
            values.append(draws)
            weights.append(np.full(len(draws), 0.5 / len(draws)))
        result = interval(np.concatenate(values), np.concatenate(weights))
        np.testing.assert_allclose(result, release["equal_pipeline_weight_interval"], atol=1e-9)
        replays[label] = {"low_median_high": result.tolist(), "verified_files": receipts}
    return replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    manifest = read(RESULT / "gwtc5_manifest.json")
    published = read(RESULT / "gwtc_literature_reference.json")
    local = manifest["local_files"]
    files = manifest["public_event_files"]
    snapshot = {}
    for k, p in (("search_summary", local["search_summary"]), ("pe_summary", local["pe_summary"])):
        snapshot[k] = file_check(ROOT / p["path"], p["bytes"], p["checksum"])
    with h5py.File(ROOT / local["search_summary"]["path"]) as data:
        search_rows = [row_dict(row) for row in data["search_summary"]]
    with h5py.File(ROOT / local["pe_summary"]["path"]) as data:
        pe_rows = data["summary_info"][:]
    pe = preferred_pe_rows(pe_rows)
    assert len(search_rows) == len(set(row["gw_name"] for row in search_rows)) == len(manifest["events"])
    assert set(row["gw_name"] for row in search_rows) == set(row["gw_name"] for row in manifest["events"])
    assert set(pe) == {row["gw_name"] for row in manifest["events"] if row["pe_summary_available"]}
    periods = Counter("O4b" if row["gps_time"] >= O4B_START_GPS else "pre_O4b_engineering" for row in search_rows)
    far_flags = {str(k): sum(row["far"] * SECONDS_PER_YEAR < k for row in search_rows) for k in (1, .25)}

    pe_candidates = [(DATA / "pe" / name, row["size_bytes"], row["checksum"])
                     for name, row in files.items() if (DATA / "pe" / name).is_file()
                     and (DATA / "pe/.checksums" / (name + ".json")).is_file()]
    injections = [(ROOT / row["path"], row["bytes"], row["checksum"]) for row in local["injections"].values()]
    with ThreadPoolExecutor(max_workers=2) as executor:
        verified = list(executor.map(lambda x: file_check(*x), [*injections, *pe_candidates]))
    event_pe = read(RESULT / "gwtc5_event_pe_audit.json")
    snapshot["candidate_count"] = len(search_rows)
    snapshot["periods"] = dict(periods)
    snapshot["far_flag_counts_per_year"] = far_flags
    snapshot["pe_summary_waveform_row_count"] = len(pe_rows)
    snapshot["pe_summary_event_count"] = len(pe)
    snapshot["public_joint_pe_files_listed"] = len(files)
    snapshot["rehash_verified_joint_pe_files"] = len(pe_candidates)
    snapshot["rehash_verified_joint_pe_bytes"] = sum(r["bytes"] for r in verified[len(injections):])
    snapshot["event_pe_prior_audited"] = event_pe["n_events_with_supported_pe_prior"]
    snapshot["checksums_recomputed"] = verified
    print(f"Rehashed {len(pe_candidates)} joint PE and {len(injections)} injection files", flush=True)

    audits.OUT_DIR = args.scratch
    domain = audits.domain_audit(manifest)
    saved_domain = read(RESULT / "gwtc5_domain_shift.json")
    report_diff = {}
    for label, values in domain["features"].items():
        old = saved_domain["features"][label]
        assert old["observed_above_95th_percentile"] == values["observed_above_95th_percentile"]
        report_diff[label] = max(abs(values[k] - old[k]) for k in values if isinstance(values[k], float))
    snapshot["domain_shift_recomputed"] = domain
    snapshot["domain_replay_max_abs_delta_by_feature"] = report_diff
    injection_replay = {}
    old_inj = read(RESULT / "gwtc5_injection_audit.json")
    for key, row in local["injections"].items():
        result = audits.audit_injections(key, ROOT / row["path"])
        previous = old_inj["sources"][key]
        assert result["n_rows"] == previous["n_rows"]
        for run, gates in result["by_period"].items():
            for mode, s in gates.items():
                pair = previous["by_period"][run][mode]
                assert s["recovered_rows"] == pair["recovered_rows"]
                for h, row in s["h0_audit"].items():
                    np.testing.assert_allclose(tuple(row.values()), tuple(pair["h0_audit"][h].values()), rtol=1e-10)
        injection_replay[key] = {"n_rows": result["n_rows"], "by_period": result["by_period"]}
        print(f"Replayed {key}: {result['n_rows']:,} injection rows", flush=True)
    snapshot["injection_counts_recomputed"] = injection_replay
    snapshot["all_candidate_hbi_gate_pass"] = manifest["gate_status"]["event_hbi_gate_pass"]
    snapshot["three_way_comparison_gate_pass"] = manifest["gate_status"]["three_way_comparison_gate_pass"]
    snapshot["external_literature_record"] = published
    snapshot["external_literature_replayed"] = replay_public_posteriors(published)
    (OUT / "gwtc5_reaudit.json").write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
