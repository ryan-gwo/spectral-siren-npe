"""Resolve prior-box integration for the largest Stage A normalization discrepancies."""

from __future__ import annotations

import argparse

import h5py
import numpy as np
import torch
import yaml

from stage_a_audit import CONFIG, OUT, ROOT, load_model, read_json, write_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=str, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    model, _, _ = load_model(cfg)
    torch.set_num_threads(2)
    torch.manual_seed(20261205)
    audit = read_json(OUT / "stage_a_precision.json")["benchmark"]["flow_normalization_checks"]
    selected = sorted(audit, key=lambda r: abs(r["integral_after_mc_box_correction"] - 1), reverse=True)[:4]
    records = []
    with h5py.File(ROOT / cfg["dataset_dir"] / "stage_a_n150_test_sbc.h5") as data:
        for row in selected:
            i = row["catalog_id"]
            ctx = model.encode(torch.from_numpy(data["x"][i:i+1]))
            dist = model.head.flow(ctx)
            mass = []
            for n in (241, 481):
                h = np.linspace(40., 120., n)
                mu = np.linspace(25., 45., n)
                hh, mm = np.meshgrid(h, mu, indexing="ij")
                query = torch.from_numpy(np.stack([hh.ravel(), mm.ravel()], axis=-1).astype(np.float32))[:, None]
                lp = torch.cat([model.head.log_prob_box(b, ctx, z_box=torch.ones(1))
                                for b in query.split(1024)]).numpy().reshape(n,n)
                raw = np.exp(lp.astype(np.float64))
                z_grid = float(np.trapezoid(np.trapezoid(raw, mu, axis=1), h))
                mass.append(z_grid)
                if n == 481:
                    np.savez_compressed(f"{args.scratch}/npe_refined_case_{i}.npz",
                                        h=h, mu=mu, npe=raw/z_grid)
            hits = 0
            samples_per_block = 16384
            blocks = 16
            for _ in range(blocks):
                u = dist.sample((samples_per_block,))
                hits += int(torch.all((u >= -1) & (u <= 1), dim=-1).sum().item())
            total = blocks * samples_per_block
            z_mc = hits/total
            records.append({
                "catalog_id": i, "grid_orders": [120,241,481],
                "box_masses_grid": [row["grid_box_mass"], *mass],
                "box_mass_mc": z_mc, "mc_sample_size": total,
                "mc_standard_error": float(np.sqrt(z_mc*(1-z_mc)/total)),
                "raw_density_481_cell_integral_after_box_mc_correction": mass[-1]/z_mc,
            })
            print(i, records[-1], flush=True)
    write_json(OUT / "flow_box_refinement.json", records)


if __name__ == "__main__":
    main()
