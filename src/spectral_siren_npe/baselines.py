"""Hand-crafted summary baseline models: Model 1a (XGBoost) & Model 1b (Summary + NSF)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from spectral_siren_npe.models import BoxPriorNSFHead, ResidualMLPBlock


class XGBoostPointEstimator:
    """Model 1a: Per-parameter XGBoost point regressor on hand-crafted summary features."""

    def __init__(
        self,
        param_names: Sequence[str],
        n_estimators: int = 1500,
        max_depth: int = 6,
        learning_rate: float = 0.03,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 2.0,
        early_stopping_rounds: int = 50,
        n_jobs: int = 8,
        seed: int = 42,
    ) -> None:
        self.param_names = list(param_names)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.n_jobs = int(n_jobs)
        self.seed = int(seed)
        self.models: List[object] = []

    def fit(
        self,
        train_feat: np.ndarray,
        train_theta: np.ndarray,
        val_feat: np.ndarray,
        val_theta: np.ndarray,
    ) -> "XGBoostPointEstimator":
        import xgboost as xgb  # Lazy import so torch processes never load libomp eagerly

        self.models = []
        for j in range(len(self.param_names)):
            reg = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_lambda=self.reg_lambda,
                early_stopping_rounds=self.early_stopping_rounds,
                random_state=self.seed + j,
                n_jobs=self.n_jobs,
                tree_method="hist",
            )
            reg.fit(
                train_feat,
                train_theta[:, j],
                eval_set=[(val_feat, val_theta[:, j])],
                verbose=False,
            )
            self.models.append(reg)
        return self

    def predict(self, feat: np.ndarray) -> np.ndarray:
        preds = [m.predict(feat) for m in self.models]  # type: ignore[attr-defined]
        return np.stack(preds, axis=-1)

    def evaluate(self, feat: np.ndarray, theta_true: np.ndarray) -> Dict[str, Dict[str, float]]:
        pred = self.predict(feat)
        metrics: Dict[str, Dict[str, float]] = {}
        for j, name in enumerate(self.param_names):
            err = pred[:, j] - theta_true[:, j]
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(err))
            ss_res = float(np.sum(err ** 2))
            ss_tot = float(np.sum((theta_true[:, j] - np.mean(theta_true[:, j])) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            metrics[name] = {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2}
        return metrics


def run_xgboost_isolated(
    train_feat: np.ndarray,
    train_theta: np.ndarray,
    val_feat: np.ndarray,
    val_theta: np.ndarray,
    test_feat: np.ndarray,
    test_theta: np.ndarray,
    param_names: Sequence[str],
    n_estimators: int = 1500,
    max_depth: int = 6,
    learning_rate: float = 0.03,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    reg_lambda: float = 2.0,
    early_stopping_rounds: int = 50,
    n_jobs: int = 8,
    seed: int = 42,
    timeout_sec: int = 600,
) -> Dict[str, Dict[str, float]]:
    """Train and evaluate XGBoost in a PyTorch-free subprocess to avoid macOS libomp clashes."""
    cfg_json = json.dumps(
        {
            "param_names": list(param_names),
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
            "learning_rate": float(learning_rate),
            "subsample": float(subsample),
            "colsample_bytree": float(colsample_bytree),
            "reg_lambda": float(reg_lambda),
            "early_stopping_rounds": int(early_stopping_rounds),
            "n_jobs": int(n_jobs),
            "seed": int(seed),
        }
    )
    with tempfile.TemporaryDirectory(prefix="xgb_iso_") as tmpdir:
        tmp = Path(tmpdir)
        in_npz = tmp / "xgb_input.npz"
        out_json = tmp / "xgb_metrics.json"
        np.savez(
            in_npz,
            train_feat=np.asarray(train_feat, dtype=np.float32),
            train_theta=np.asarray(train_theta, dtype=np.float64),
            val_feat=np.asarray(val_feat, dtype=np.float32),
            val_theta=np.asarray(val_theta, dtype=np.float64),
            test_feat=np.asarray(test_feat, dtype=np.float32),
            test_theta=np.asarray(test_theta, dtype=np.float64),
            cfg_json=np.array(cfg_json),
        )
        subprocess.run(
            [sys.executable, "-m", "spectral_siren_npe.xgb_runner", str(in_npz), str(out_json)],
            check=True,
            timeout=int(timeout_sec),
        )
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)


class SummaryFlowNPE(nn.Module):
    """Model 1b: Hand-crafted Summary Features + Conditional Neural Spline Flow.

    Shares the exact same BoxPriorNSFHead architecture and training budget as Model 2a
    to isolate representation learning vs. manual summary statistics.
    """

    def __init__(
        self,
        feat_dim: int,
        low: np.ndarray,
        high: np.ndarray,
        hidden_dim: int = 128,
        cond_dim: int = 128,
        transforms: int = 5,
        bins: int = 8,
        flow_hidden: Tuple[int, ...] = (128, 128),
        feat_mean: Optional[np.ndarray] = None,
        feat_std: Optional[np.ndarray] = None,
        clip_val: float = 10.0,
        dropout: float = 0.15,
        transform_mode: str = "linear",
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.clip_val = float(clip_val)
        self.dropout = float(dropout)
        mean_init = (
            np.zeros(feat_dim, dtype=np.float32)
            if feat_mean is None
            else np.asarray(feat_mean, dtype=np.float32)
        )
        std_init = (
            np.ones(feat_dim, dtype=np.float32)
            if feat_std is None
            else np.asarray(feat_std, dtype=np.float32)
        )
        self.register_buffer("feat_mean", torch.as_tensor(mean_init, dtype=torch.float32))
        self.register_buffer(
            "feat_std", torch.as_tensor(np.maximum(std_init, 1e-6), dtype=torch.float32)
        )

        self.encoder = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            ResidualMLPBlock(hidden_dim, dropout=self.dropout),
            ResidualMLPBlock(hidden_dim, dropout=self.dropout),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cond_dim),
        )
        self.head = BoxPriorNSFHead(
            theta_dim=len(low),
            context_dim=cond_dim,
            low=low,
            high=high,
            transforms=transforms,
            bins=bins,
            hidden_features=flow_hidden,
            transform_mode=transform_mode,
        )

    def normalize_features(self, f: torch.Tensor) -> torch.Tensor:
        return torch.clamp((f - self.feat_mean) / self.feat_std, -self.clip_val, self.clip_val)

    def encode(self, f: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.normalize_features(f))

    def loss(self, theta: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        ctx = self.encode(f)
        return self.head.loss(theta, ctx)

    @torch.no_grad()
    def sample_posterior(
        self, f: torch.Tensor, n_samples: int = 1000, n_z_mc: int = 4096
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = self.encode(f)
        return self.head.sample_box(ctx, n_samples=n_samples, n_z_mc=n_z_mc)

    @torch.no_grad()
    def log_prob(
        self,
        theta: torch.Tensor,
        f: torch.Tensor,
        z_box: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> torch.Tensor:
        ctx = self.encode(f)
        return self.head.log_prob_box(theta, ctx, z_box=z_box, n_z_mc=n_z_mc)


class SummaryFlowNPEEnsemble(nn.Module):
    """Equal-weight mixture of independently trained Summary+NSF models.

    Each component uses the same summary representation and prior box. The mixture
    keeps a normalized posterior density, while averaging independent optimization
    seeds reduces seed-specific calibration artifacts in the hand-crafted baseline.
    """

    def __init__(self, models: Sequence[SummaryFlowNPE]) -> None:
        super().__init__()
        if not models:
            raise ValueError("SummaryFlowNPEEnsemble requires at least one component")
        self.models = nn.ModuleList(models)

    def loss(self, theta: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        # The ensemble is evaluated after each component has been trained. This
        # average is provided for API compatibility with the common train harness.
        return torch.stack([m.loss(theta, f) for m in self.models]).mean()

    @torch.no_grad()
    def sample_posterior(
        self, f: torch.Tensor, n_samples: int = 1000, n_z_mc: int = 4096
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_components = len(self.models)
        base = int(n_samples) // n_components
        remainder = int(n_samples) - base * n_components
        samples = []
        z_boxes = []
        for idx, model in enumerate(self.models):
            n_draw = base + (1 if idx < remainder else 0)
            if n_draw <= 0:
                continue
            sample, z_box = model.sample_posterior(f, n_samples=n_draw, n_z_mc=n_z_mc)
            samples.append(sample)
            z_boxes.append(z_box)
        if not samples:
            raise ValueError("n_samples must be positive")
        return torch.cat(samples, dim=1), torch.stack(z_boxes).mean(dim=0)

    @torch.no_grad()
    def log_prob(
        self,
        theta: torch.Tensor,
        f: torch.Tensor,
        z_box: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> torch.Tensor:
        component_log_probs = [
            model.log_prob(theta, f, z_box=z_box, n_z_mc=n_z_mc)
            for model in self.models
        ]
        return torch.logsumexp(torch.stack(component_log_probs, dim=0), dim=0) - np.log(len(self.models))
