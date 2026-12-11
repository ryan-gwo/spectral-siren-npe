"""Phase 3 Step 2.2: Stage B (4D: H0, mu_m, alpha, kappa) MCMC HBI & NPE Verification."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from scripts.phase3_common import run_highd_stage_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Stage B (4D) Exp 2 Runner")
    parser.add_argument("--no-reuse", action="store_true", help="Retrain models even if checkpoints exist.")
    args = parser.parse_args()

    with open("configs/phase3_exp2_exp3.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = run_highd_stage_experiment(
        stage_name="stage_b",
        stage_label="Stage B (4D)",
        cfg=cfg,
        corner_param_names=("H0", "mu_m", "alpha", "kappa"),
        reuse_checkpoints=not args.no_reuse,
    )
    for key in ("summary_nsf", "deepsets_nsf", "settransformer_nsf"):
        sd = res[f"sbc_{key}"]
        cd = res[f"hbi_comparison_{key}"]
        print(
            f"[Stage B Summary] {key}: cov={sd['coverage_pass_count']}/{sd['coverage_total_checks']}, "
            f"h0_tarp={sd['h0_and_tarp_gates_pass']}, ELPD={sd['elpd_mean']:.3f}, "
            f"H0_w68={sd['marginal_coverage']['H0']['width68_median']:.2f}, "
            f"margH0_KL={sd['marginal_h0_kl_mean_nats']:.3f}, W1_H0={cd['mean_w1_sigma']['H0']:.3f}sig",
            flush=True,
        )


if __name__ == "__main__":
    main()
