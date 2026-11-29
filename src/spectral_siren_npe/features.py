"""Permutation-invariant hand-crafted catalog summary features for Model 1a & 1b."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def _safe_moments_and_quantiles(
    vals: np.ndarray, quantiles: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
) -> np.ndarray:
    """Compute mean, std, skew, excess kurtosis, and quantiles along axis=1 safely."""
    mean = np.mean(vals, axis=1, keepdims=True)
    diff = vals - mean
    var = np.mean(diff ** 2, axis=1, keepdims=True)
    std = np.sqrt(np.maximum(var, 1e-12))
    z = diff / std
    skew = np.mean(z ** 3, axis=1, keepdims=True)
    kurt = np.mean(z ** 4, axis=1, keepdims=True) - 3.0
    qs = np.quantile(vals, quantiles, axis=1).T  # (B, Q)
    return np.concatenate([mean, std, skew, kurt, qs], axis=1)


def extract_catalog_features(x: np.ndarray) -> np.ndarray:
    """Extract permutation-invariant fixed-length summary features from catalog(s).

    Supports shape (N, 4) -> (F,) or (B, N, 4) -> (B, F).
    Columns of x: (ln_Mc_obs, q_obs, ln_dL_obs, sigma_ln_dL_i).
    """
    arr = np.asarray(x, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[-1] != 4:
        raise ValueError(f"Expected (N, 4) or (B, N, 4), got {arr.shape}")

    bsz, n_ev, _ = arr.shape
    ln_mc = arr[:, :, 0]
    q_obs = np.clip(arr[:, :, 1], 1e-4, 1.0)
    ln_dL = arr[:, :, 2]
    sig_dL = arr[:, :, 3]

    # Derived observed detector-frame primary mass proxy ln(m1_det_obs)
    ln_m1_det = ln_mc + 0.2 * np.log1p(q_obs) - 0.6 * np.log(q_obs)

    feats = []
    # 1. Per-column moments + 7 quantiles: 4 * 11 = 44 features
    for col in (ln_mc, q_obs, ln_dL, sig_dL):
        feats.append(_safe_moments_and_quantiles(col))

    # 2. Derived ln(m1_det_obs) moments + 5 quantiles: 9 features
    feats.append(
        _safe_moments_and_quantiles(ln_m1_det, quantiles=(0.10, 0.25, 0.50, 0.75, 0.90))
    )

    # 3. Distance-binned mass summaries across 5 quantile bins of ln(dL_obs): 5 * 9 = 45 features
    order = np.argsort(ln_dL, axis=1)
    row_idx = np.arange(bsz)[:, None]
    ln_dL_s = ln_dL[row_idx, order]
    ln_mc_s = ln_mc[row_idx, order]
    ln_m1_s = ln_m1_det[row_idx, order]
    bin_edges = np.linspace(0, n_ev, 6, dtype=int)
    for b_lo, b_hi in zip(bin_edges[:-1], bin_edges[1:]):
        if b_hi <= b_lo:
            feats.append(np.zeros((bsz, 9), dtype=np.float64))
            continue
        dl_b = ln_dL_s[:, b_lo:b_hi]
        mc_b = ln_mc_s[:, b_lo:b_hi]
        m1_b = ln_m1_s[:, b_lo:b_hi]
        mc_q = np.quantile(mc_b, [0.25, 0.50, 0.75, 0.90], axis=1).T
        m1_q = np.quantile(m1_b, [0.50, 0.75], axis=1).T
        feats.append(
            np.concatenate(
                [
                    np.mean(dl_b, axis=1, keepdims=True),
                    np.mean(mc_b, axis=1, keepdims=True),
                    np.std(mc_b, axis=1, keepdims=True),
                    mc_q,
                    m1_q,
                ],
                axis=1,
            )
        )

    # 4. Linear OLS Hubble-slope proxies (ln_Mc vs ln_dL, ln_m1_det vs ln_dL, and vs dL_Gpc): 4 features
    dL_gpc = np.exp(ln_dL) / 1000.0
    for x_var, y_var in [
        (ln_dL, ln_mc),
        (ln_dL, ln_m1_det),
        (dL_gpc, ln_mc),
        (dL_gpc, ln_m1_det),
    ]:
        xm = np.mean(x_var, axis=1, keepdims=True)
        ym = np.mean(y_var, axis=1, keepdims=True)
        dx = x_var - xm
        dy = y_var - ym
        slope = np.sum(dx * dy, axis=1, keepdims=True) / np.maximum(
            np.sum(dx * dx, axis=1, keepdims=True), 1e-12
        )
        intercept = ym - slope * xm
        feats.append(slope)
        feats.append(intercept)

    # 5. Normalized 2D histogram of (ln_Mc_obs, ln_dL_obs) on 6x6 grid: 36 features
    mc_edges = np.linspace(1.5, 5.2, 7)
    dl_edges = np.linspace(5.5, 9.6, 7)
    mc_bin = np.clip(np.searchsorted(mc_edges, ln_mc, side="right") - 1, 0, 5)
    dl_bin = np.clip(np.searchsorted(dl_edges, ln_dL, side="right") - 1, 0, 5)
    flat_bin = mc_bin * 6 + dl_bin  # (B, N)
    hist_2d = np.zeros((bsz, 36), dtype=np.float64)
    for b in range(bsz):
        hist_2d[b] = np.bincount(flat_bin[b], minlength=36) / float(n_ev)
    feats.append(hist_2d)

    # 6. Pairwise correlations of the 4 raw features (6) + ln(N) (1): 7 features
    cols = [ln_mc, q_obs, ln_dL, sig_dL]
    norm_cols = [
        (c - np.mean(c, axis=1, keepdims=True))
        / np.sqrt(np.maximum(np.var(c, axis=1, keepdims=True), 1e-12))
        for c in cols
    ]
    for a in range(4):
        for b in range(a + 1, 4):
            feats.append(np.mean(norm_cols[a] * norm_cols[b], axis=1, keepdims=True))
    feats.append(np.full((bsz, 1), np.log(float(n_ev)), dtype=np.float64))

    out = np.concatenate(feats, axis=1).astype(np.float32)
    return out[0] if single else out


class FeatureStandardizer:
    """Zero-mean unit-variance standardizer for tabular summary vectors."""

    def __init__(self, clip_val: float = 10.0) -> None:
        self.clip_val = float(clip_val)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "FeatureStandardizer":
        arr = np.asarray(X, dtype=np.float64)
        self.mean = np.mean(arr, axis=0)
        self.std = np.maximum(np.std(arr, axis=0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureStandardizer must be fitted before transform().")
        arr = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return np.clip(arr, -self.clip_val, self.clip_val).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "clip_val": self.clip_val,
            "mean": None if self.mean is None else self.mean.astype(np.float32),
            "std": None if self.std is None else self.std.astype(np.float32),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "FeatureStandardizer":
        obj = cls(clip_val=float(state["clip_val"]))
        obj.mean = None if state["mean"] is None else np.asarray(state["mean"], dtype=np.float64)
        obj.std = None if state["std"] is None else np.asarray(state["std"], dtype=np.float64)
        return obj
