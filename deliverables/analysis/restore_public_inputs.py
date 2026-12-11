"""Restore the exact public inputs used in the archived course analyses."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from phase5_download_gwtc5 import INJECTION_FILES, fetch, record_index


def restore_plan(include_o4a):
    reaudit = json.loads((ROOT / "deliverables/validation/gwtc5_reaudit.json").read_text())
    manifest = json.loads((ROOT / "results/phase5/gwtc5_manifest.json").read_text())
    plan = [("candidate", reaudit["search_summary"]), ("pe_part1", reaudit["pe_summary"])]
    injection_records = {filename: record for record, filename in INJECTION_FILES.items()}
    for entry in reaudit["checksums_recomputed"]:
        path = Path(entry["path"])
        if path.parent.name == "injections":
            record = injection_records[path.name]
        else:
            url = manifest["public_event_files"][path.name]["url"]
            record = urlsplit(url).path.split("/")[3]
        plan.append((record, entry))
    for release in reaudit["external_literature_replayed"].values():
        for entry in release["verified_files"]:
            plan.append((Path(entry["path"]).parent.name, entry))
    if include_o4a:
        o4a = json.loads((ROOT / "data/lvk/o4a_sensitivity/manifest.json").read_text())
        plan.append(("16740117", {
            "path": o4a["hdf_path"],
            "bytes": 1442289200,
            "md5": "1cf34f975ebbb3c8cce461ee26467cd6",
        }))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print the plan without downloading")
    parser.add_argument("--o4a", action="store_true", help="Also restore the Phase 1 calibration injection file")
    args = parser.parse_args()
    plan = restore_plan(args.o4a)
    size = sum(entry["bytes"] for _, entry in plan)
    print(f"{len(plan)} archived public inputs ({size / 1e9:.3f} GB total)", flush=True)
    if args.list:
        for record, entry in plan:
            print(record, entry["md5"], entry["path"])
        return

    indexes = {record: record_index(record) for record in dict.fromkeys(record for record, _ in plan)}
    jobs = []
    for record, entry in plan:
        path = ROOT / entry["path"]
        item = indexes[record][path.name]
        if item["size"] != entry["bytes"] or item["checksum"] != "md5:" + entry["md5"]:
            raise ValueError(f"Zenodo metadata no longer matches the archived input: {path.name}")
        jobs.append((item, path.parent))
    with ThreadPoolExecutor(max_workers=2) as executor:
        for future in [executor.submit(fetch, *job) for job in jobs]:
            future.result()


if __name__ == "__main__":
    main()
