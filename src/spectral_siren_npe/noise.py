"""Smooth 4D single-event observation noise kernel and Lambda-independent K_obs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from spectral_siren_npe.selection import DetectorSNRModel, finn_chernoff_pdf


@dataclass(frozen=True)
class NoiseKernelConfig:
    """Parameterized single-event PE noise scales calibrated to typical O4a BBHs."""

    c_mc: float = 0.45
    sigma_mc_min: float = 0.005
    sigma_mc_max: float = 0.25

    c_q: float = 1.6
    sigma_q_min: float = 0.02
    sigma_q_max: float = 0.40
    q_obs_min: float = 0.05
    q_obs_max: float = 1.0

    sigma_dL_min: float = 0.15
    sigma_dL_max: float = 0.45
    a0: float = -2.3
    a_rho: float = 14.0
    a_theta: float = 2.0
    tau_sigma: float = 0.28


class ObservationNoiseKernel:
    """Smooth conditional observation noise p(x_i | Mc_det, q, dL_gw, Theta, rho_obs).

    Observation vector:
        x_i = (ln_Mc_obs, q_obs, ln_dL_obs, sigma_ln_dL_i)

    Uses a smooth logit-normal covariate distribution for sigma_ln_dL_i in
    (sigma_dL_min, sigma_dL_max) so K_obs(x_i | Mc_det, q, dL_gw) is strictly
    smooth, properly normalized, and free of Dirac delta singularities.
    """

    def __init__(self, config: NoiseKernelConfig | None = None) -> None:
        self.cfg = NoiseKernelConfig() if config is None else config

    def sigma_ln_mc(self, rho_obs: ArrayLike) -> np.ndarray:
        rho = np.asarray(rho_obs, dtype=np.float64)
        return np.clip(self.cfg.c_mc / rho, self.cfg.sigma_mc_min, self.cfg.sigma_mc_max)

    def sigma_q(self, q: ArrayLike, rho_obs: ArrayLike) -> np.ndarray:
        q_arr = np.asarray(q, dtype=np.float64)
        rho = np.asarray(rho_obs, dtype=np.float64)
        raw = (self.cfg.c_q / rho) * np.sqrt(np.maximum(q_arr * (1.0 - 0.5 * q_arr) + 0.05, 1e-6))
        return np.clip(raw, self.cfg.sigma_q_min, self.cfg.sigma_q_max)

    def mu_logit_sigma_dL(self, theta: ArrayLike, rho_obs: ArrayLike) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        rho = np.asarray(rho_obs, dtype=np.float64)
        return self.cfg.a0 + self.cfg.a_rho / rho + self.cfg.a_theta * (1.0 - th)

    def _sigmoid(self, u: np.ndarray) -> np.ndarray:
        u_clip = np.clip(u, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-u_clip))

    def _sample_trunc_normal(
        self,
        rng: np.random.Generator,
        loc: np.ndarray,
        scale: np.ndarray,
        lo: float,
        hi: float,
    ) -> np.ndarray:
        cdf_lo = ndtr((lo - loc) / scale)
        cdf_hi = ndtr((hi - loc) / scale)
        u = rng.uniform(0.0, 1.0, size=loc.shape)
        # Inverse normal CDF via erfinv/ndtri in scipy.special
        from scipy.special import ndtri

        p = np.clip(cdf_lo + u * (cdf_hi - cdf_lo), 1e-12, 1.0 - 1e-12)
        return np.clip(loc + scale * ndtri(p), lo + 1e-9, hi)

    def sample(
        self,
        rng: np.random.Generator,
        Mc_det: ArrayLike,
        q: ArrayLike,
        dL_gw: ArrayLike,
        theta: ArrayLike,
        rho_obs: ArrayLike,
    ) -> np.ndarray:
        """Sample x of shape (N, 4) given latent detected source properties."""
        mc_arr, q_arr, dl_arr, th_arr, rho_arr = np.broadcast_arrays(
            np.asarray(Mc_det, dtype=np.float64),
            np.asarray(q, dtype=np.float64),
            np.asarray(dL_gw, dtype=np.float64),
            np.asarray(theta, dtype=np.float64),
            np.asarray(rho_obs, dtype=np.float64),
        )
        sig_mc = self.sigma_ln_mc(rho_arr)
        ln_mc_obs = np.log(mc_arr) + rng.normal(0.0, sig_mc)

        sig_q = self.sigma_q(q_arr, rho_arr)
        q_obs = self._sample_trunc_normal(
            rng, q_arr, sig_q, self.cfg.q_obs_min, self.cfg.q_obs_max
        )

        mu_u = self.mu_logit_sigma_dL(th_arr, rho_arr)
        u_sig = mu_u + rng.normal(0.0, self.cfg.tau_sigma, size=mu_u.shape)
        span = self.cfg.sigma_dL_max - self.cfg.sigma_dL_min
        # Clip logit away from extreme machine bounds to preserve invertibility
        u_sig = np.clip(u_sig, -15.0, 15.0)
        sig_dL = self.cfg.sigma_dL_min + span * self._sigmoid(u_sig)

        ln_dL_obs = np.log(dl_arr) + rng.normal(0.0, sig_dL)
        return np.stack([ln_mc_obs, q_obs, ln_dL_obs, sig_dL], axis=-1)

    def log_prob(
        self,
        x: ArrayLike,
        Mc_det: ArrayLike,
        q: ArrayLike,
        dL_gw: ArrayLike,
        theta: ArrayLike,
        rho_obs: ArrayLike,
    ) -> np.ndarray:
        """Exact single-event conditional log density ln p_r(x | latent)."""
        x_arr = np.asarray(x, dtype=np.float64)
        ln_mc_obs = x_arr[..., 0]
        q_obs = x_arr[..., 1]
        ln_dL_obs = x_arr[..., 2]
        sig_dL = x_arr[..., 3]

        mc_arr = np.asarray(Mc_det, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        dl_arr = np.asarray(dL_gw, dtype=np.float64)
        th_arr = np.asarray(theta, dtype=np.float64)
        rho_arr = np.asarray(rho_obs, dtype=np.float64)

        valid = (
            (q_obs > self.cfg.q_obs_min)
            & (q_obs <= self.cfg.q_obs_max)
            & (sig_dL > self.cfg.sigma_dL_min)
            & (sig_dL < self.cfg.sigma_dL_max)
            & (mc_arr > 0.0)
            & (dl_arr > 0.0)
        )

        # 1. ln Mc_obs
        sig_mc = self.sigma_ln_mc(rho_arr)
        lp_mc = -0.5 * np.log(2.0 * np.pi) - np.log(sig_mc) - 0.5 * (
            ((ln_mc_obs - np.log(np.maximum(mc_arr, 1e-12))) / sig_mc) ** 2
        )

        # 2. q_obs (truncated normal on (q_obs_min, q_obs_max])
        sig_q = self.sigma_q(q_arr, rho_arr)
        z_q = np.maximum(
            ndtr((self.cfg.q_obs_max - q_arr) / sig_q)
            - ndtr((self.cfg.q_obs_min - q_arr) / sig_q),
            1e-300,
        )
        lp_q = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sig_q)
            - 0.5 * (((q_obs - q_arr) / sig_q) ** 2)
            - np.log(z_q)
        )

        # 3. sigma_ln_dL_i (logit-normal with exact Jacobian)
        span = self.cfg.sigma_dL_max - self.cfg.sigma_dL_min
        sig_clip = np.clip(
            sig_dL, self.cfg.sigma_dL_min + 1e-12, self.cfg.sigma_dL_max - 1e-12
        )
        a = sig_clip - self.cfg.sigma_dL_min
        b = self.cfg.sigma_dL_max - sig_clip
        u_sig = np.log(a / b)
        log_jac_u = np.log(span) - np.log(a) - np.log(b)
        mu_u = self.mu_logit_sigma_dL(th_arr, rho_arr)
        lp_sig = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(self.cfg.tau_sigma)
            - 0.5 * (((u_sig - mu_u) / self.cfg.tau_sigma) ** 2)
            + log_jac_u
        )

        # 4. ln dL_obs
        lp_dl = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sig_clip)
            - 0.5 * (((ln_dL_obs - np.log(np.maximum(dl_arr, 1e-12))) / sig_clip) ** 2)
        )

        total = lp_mc + lp_q + lp_sig + lp_dl
        return np.where(valid, total, -np.inf)

    def k_obs(
        self,
        x: ArrayLike,
        Mc_det: ArrayLike,
        q: ArrayLike,
        dL_gw: ArrayLike,
        snr_model: DetectorSNRModel,
        n_theta: int = 16,
        n_rho: int = 20,
        rho_upper_sigma: float = 6.0,
    ) -> np.ndarray:
        """Lambda-independent observation+selection kernel K_obs(x | Mc_det, q, dL_gw).

        Evaluates:
            int_0^1 dTheta int_{rho_th}^infty d(rho_obs)
                p(Theta) * N(rho_obs | rho_opt, 1) * p_r(x | Mc_det, q, dL_gw, Theta, rho_obs)

        Handles the adaptive integration window around [max(rho_th, rho_opt - 6), rho_opt + 6]
        so peaked Gaussians in rho_obs are integrated accurately at all SNRs.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        mc_arr, q_arr, dl_arr = np.broadcast_arrays(
            np.asarray(Mc_det, dtype=np.float64),
            np.asarray(q, dtype=np.float64),
            np.asarray(dL_gw, dtype=np.float64),
        )
        # Ensure trailing shape compatibility with x_arr[..., 4]
        gl_tx, gl_tw = np.polynomial.legendre.leggauss(int(n_theta))
        th_nodes = 0.5 * (1.0 + gl_tx)  # (T,)
        th_w = 0.5 * gl_tw * finn_chernoff_pdf(th_nodes)  # (T,)

        gl_rx, gl_rw = np.polynomial.legendre.leggauss(int(n_rho))

        # Broadcast latent shape + (T,)
        rho_opt = snr_model.optimal_snr(
            mc_arr[..., None], q_arr[..., None], dl_arr[..., None], th_nodes
        )  # (..., T)
        rho_lo = np.maximum(snr_model.rho_th, rho_opt - rho_upper_sigma)
        rho_hi = np.maximum(rho_lo + 1e-3, rho_opt + rho_upper_sigma)
        # Check if rho_opt + rho_upper_sigma <= rho_th -> negligible detection prob
        rho_hw = 0.5 * (rho_hi - rho_lo)
        rho_mid = 0.5 * (rho_hi + rho_lo)

        # Add rho dimension (..., T, R)
        rho_nodes = rho_mid[..., None] + rho_hw[..., None] * gl_rx
        rho_pdf = np.exp(-0.5 * ((rho_nodes - rho_opt[..., None]) ** 2)) / np.sqrt(2.0 * np.pi)

        lp_r = self.log_prob(
            x_arr[..., None, None, :],
            mc_arr[..., None, None],
            q_arr[..., None, None],
            dl_arr[..., None, None],
            th_nodes[:, None],
            rho_nodes,
        )
        integrand_rho = rho_pdf * np.exp(lp_r)
        # Mask out events well below detection threshold where rho_hi is right at rho_th + 1e-3
        int_rho = np.sum(integrand_rho * gl_rw, axis=-1) * rho_hw  # (..., T)
        return np.sum(int_rho * th_w, axis=-1)

    def sample_detector_importance_proposal(
        self,
        rng: np.random.Generator,
        x_single: np.ndarray,
        n_samples: int,
        snr_model: DetectorSNRModel,
        mc_pad_sigma: float = 5.0,
        dL_pad_sigma: float = 5.0,
        n_theta_k: int = 12,
        n_rho_k: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Draw Lambda-independent detector-frame importance samples for one event x_single.

        Returns (Mc_det, q, dL_gw, k_over_prop) where for any Lambda:
            p(x_single, det | Lambda) approx mean( p_det(Mc_det, q, dL_gw | Lambda) * k_over_prop ).
        """
        ln_mc_obs, q_obs, ln_dL_obs, sig_dL = [float(v) for v in x_single]
        n = int(n_samples)

        # Conservative broad proposal covering observation noise across all SNRs >= 8
        sig_mc_prop = max(0.08, self.cfg.c_mc / snr_model.rho_th * 1.5)
        ln_mc_samples = ln_mc_obs + rng.normal(0.0, sig_mc_prop, size=n)
        mc_samples = np.exp(ln_mc_samples)
        log_prop_mc = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sig_mc_prop)
            - 0.5 * (((ln_mc_samples - ln_mc_obs) / sig_mc_prop) ** 2)
            - ln_mc_samples
        )

        # Broad truncated normal proposal for q in (0.01, 1.0]
        sig_q_prop = max(0.22, self.cfg.c_q / snr_model.rho_th * 1.2)
        q_samples = self._sample_trunc_normal(
            rng, np.full(n, q_obs), np.full(n, sig_q_prop), 0.01, 1.0
        )
        zq_prop = max(
            ndtr((1.0 - q_obs) / sig_q_prop) - ndtr((0.01 - q_obs) / sig_q_prop), 1e-300
        )
        log_prop_q = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sig_q_prop)
            - 0.5 * (((q_samples - q_obs) / sig_q_prop) ** 2)
            - np.log(zq_prop)
        )

        # Broad lognormal proposal for dL_gw centered at ln_dL_obs
        sig_dl_prop = max(0.25, 1.25 * sig_dL)
        ln_dl_samples = ln_dL_obs + rng.normal(0.0, sig_dl_prop, size=n)
        dl_samples = np.exp(ln_dl_samples)
        log_prop_dl = (
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sig_dl_prop)
            - 0.5 * (((ln_dl_samples - ln_dL_obs) / sig_dl_prop) ** 2)
            - ln_dl_samples
        )

        prop_pdf = np.exp(log_prop_mc + log_prop_q + log_prop_dl)
        k_vals = self.k_obs(
            x_single[None, :],
            mc_samples,
            q_samples,
            dl_samples,
            snr_model=snr_model,
            n_theta=n_theta_k,
            n_rho=n_rho_k,
        )
        k_over_prop = k_vals / np.maximum(prop_pdf, 1e-300)
        return mc_samples, q_samples, dl_samples, k_over_prop
