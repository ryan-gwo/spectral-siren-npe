"""Fetch the GWOSC results-paper release and verify Zenodo file checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "lvk" / "gwtc5" / "gwosc_v9"
RECORDS = {
    "candidate": "20348004",
    "pe_part1": "20348005",
    "pe_part2": "20348006",
    "sensitivity_o4ab": "19500064",
    "sensitivity_o1234ab": "19500052",
}
SEARCH_FILE = "IGWN-GWTC5p0-29ebe06b7_25-SearchSummaryTable.hdf5"
PE_SUMMARY_FILE = "IGWN-GWTC5p0-29ebe06b7_25-PESummaryTable.hdf5"
INJECTION_FILES = {
    "sensitivity_o4ab": "samples-rpo4ab-1366933504-55469568-clipped.hdf",
    "sensitivity_o1234ab": "mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf",
}


def md5(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def record_index(key: str) -> dict:
    record_id = RECORDS.get(key, key)
    if not record_id.isdecimal():
        raise ValueError(f"Unknown Zenodo record {key}")
    path = DATA_DIR / f"zenodo_{record_id}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = subprocess.check_output(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
             "--connect-timeout", "15", "--max-time", "60", f"https://zenodo.org/api/records/{record_id}"]
        )
        record = json.loads(payload)
        if not record.get("files") or str(record["id"]) != record_id:
            raise ValueError(f"Unexpected Zenodo metadata for {key}")
        temporary = path.with_suffix(".json.partial")
        temporary.write_bytes(payload)
        temporary.replace(path)
    record = json.loads(path.read_bytes())
    return {item["key"]: item for item in record["files"]}


def verified(path: Path, item: dict) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == item["size"]
        and item["checksum"] == "md5:" + md5(path)
    )


def fetch(item: dict, directory: Path) -> Path:
    path = directory / item["key"]
    directory.mkdir(parents=True, exist_ok=True)
    if verify_receipt(path, item):
        return path
    if path.exists():
        raise ValueError(f"Existing release file failed validation: {path}")
    partial = path.with_name(path.name + ".partial")
    receipt = directory / ".checksums" / f"{path.name}.json"
    print(f"Fetching {path.name} ({item['size'] / 1e6:.1f} MB)", flush=True)
    aria_state = partial.with_name(partial.name + ".aria2")
    if aria_state.is_file() or not partial.exists() or partial.stat().st_size < item["size"]:
        aria = shutil.which("aria2c")
        if aria and item["size"] >= 64 * 1024**2:
            # Multiple checked byte ranges speed up the large public HDF files.
            command = [aria, "--continue=true", "--auto-file-renaming=false", "--file-allocation=none",
                       "--max-connection-per-server=4", "--split=4", "--min-split-size=16M",
                       "--max-tries=6", "--retry-wait=5", "--connect-timeout=20", "--timeout=60",
                       "--summary-interval=0", "--show-console-readout=false", "--console-log-level=warn",
                       f"--checksum=md5={item['checksum'].split(':', 1)[1]}",
                       "--dir", str(directory), "--out", partial.name, item["links"]["self"]]
        elif aria_state.is_file():
            raise RuntimeError(f"The saved segmented transfer for {partial.name} requires aria2c")
        else:
            command = ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "4",
                       "--retry-delay", "3", "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "120",
                       "--continue-at", "-", "--output", str(partial), item["links"]["self"]]
        subprocess.run(command, check=True)
    if not verified(partial, item):
        raise ValueError(f"Downloaded file failed validation: {partial}")
    partial.replace(path)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"checksum": item["checksum"], "size": item["size"],
                                   "mtime_ns": path.stat().st_mtime_ns}), encoding="utf-8")
    print(f"Verified {path.name}", flush=True)
    return path


def verify_receipt(path: Path, item: dict, *, rehash: bool = False) -> bool:
    receipt = path.parent / ".checksums" / f"{path.name}.json"
    if not path.is_file():
        return False
    if not rehash and receipt.is_file():
        stat = path.stat()
        try:
            cached = json.loads(receipt.read_text(encoding="utf-8"))
        except ValueError:
            cached = None
        if stat.st_size == item["size"]:
            return cached == {"checksum": item["checksum"], "size": stat.st_size, "mtime_ns": stat.st_mtime_ns} or verified(path, item)
    return verified(path, item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--injections", action="store_true", help="Fetch the two sensitivity HDF files")
    parser.add_argument("--pe", action="store_true", help="Fetch all public event posterior HDF files")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")

    indexes = {key: record_index(key) for key in RECORDS}
    fetch(indexes["candidate"][SEARCH_FILE], DATA_DIR)
    fetch(indexes["pe_part1"][PE_SUMMARY_FILE], DATA_DIR)
    for key in INJECTION_FILES:
        readme = next(item for name, item in indexes[key].items() if name.endswith(".md"))
        fetch(readme, DATA_DIR)

    jobs = []
    if args.injections:
        jobs.extend((indexes[key][name], DATA_DIR / "injections") for key, name in INJECTION_FILES.items())
    if args.pe:
        pe_items = {
            name: item for key in ("pe_part1", "pe_part2") for name, item in indexes[key].items()
            if name.endswith(".hdf5") and "PESummaryTable" not in name
        }
        def transfer_priority(item):
            partial = DATA_DIR / "pe" / (item["key"] + ".partial")
            return (not partial.exists(), -item["size"])

        jobs.extend((item, DATA_DIR / "pe") for item in sorted(pe_items.values(), key=transfer_priority))
    missing_bytes = sum(item["size"] for item, directory in jobs if not (directory / item["key"]).is_file())
    if missing_bytes > shutil.disk_usage(DATA_DIR).free:
        raise OSError(f"Insufficient disk space for {missing_bytes / 1e9:.1f} GB of GWTC-5.0 inputs")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        failures = []
        for job in [executor.submit(fetch, item, directory) for item, directory in jobs]:
            try:
                job.result()
            except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                print(exc, flush=True)
                failures.append(str(exc))
        if failures:
            raise SystemExit(f"{len(failures)} download(s) could not be verified")


if __name__ == "__main__":
    main()
