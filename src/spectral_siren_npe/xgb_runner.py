"""Subprocess runner for XGBoost point estimation (isolated from PyTorch/libomp)."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

import numpy as np
import xgboost as xgb


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m spectral_siren_npe.xgb_runner <input.npz> <output.json>")

    in_path, out_path = sys.argv[1], sys.argv[2]
    data = np.load(in_path, allow_pickle=False)
    train_feat = data["train_feat"]
    train_theta = data["train_theta"]
    val_feat = data["val_feat"]
    val_theta = data["val_theta"]
    test_feat = data["test_feat"]
    test_theta = data["test_theta"]
    cfg: Dict[str, Any] = json.loads(str(data["cfg_json"].item()))

    param_names = list(cfg["param_names"])
    n_estimators = int(cfg["n_estimators"])
    max_depth = int(cfg["max_depth"])
    learning_rate = float(cfg["learning_rate"])
    subsample = float(cfg["subsample"])
    colsample_bytree = float(cfg["colsample_bytree"])
    reg_lambda = float(cfg["reg_lambda"])
    early_stopping_rounds = int(cfg["early_stopping_rounds"])
    n_jobs = int(cfg["n_jobs"])
    seed = int(cfg["seed"])

    metrics: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(param_names):
        reg = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed + j,
            n_jobs=n_jobs,
            tree_method="hist",
        )
        reg.fit(
            train_feat,
            train_theta[:, j],
            eval_set=[(val_feat, val_theta[:, j])],
            verbose=False,
        )
        pred = reg.predict(test_feat)
        err = pred - test_theta[:, j]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        bias = float(np.mean(err))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((test_theta[:, j] - np.mean(test_theta[:, j])) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        metrics[name] = {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2}

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
