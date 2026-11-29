"""Deterministic 2D Grid HBI (Model 0 for Stage A) and shared HBI utilities."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import (
    STAGE_PRIORS,
    PowerLawPeakMassModel,
    PriorSpec,
    RedshiftRateModel,
    chirp_mass,
    conditional_q_pdf,
    talbot_thrane_smoothing,
    truncated_powerlaw_pdf,
)
from spectral_siren_npe.selection import DetectorSNRModel


def _piecewise_gl_nodes_weights(
    segments: Sequence[Tuple[float, float, int]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 1D Gauss-Legendre nodes and weights concatenated across sub-segments."""
    nodes_all, weights_all = [], []
    for lo, hi, order in segments:
        if hi - lo <= 1e-12:
            continue
        gx, gw = np.polynomial.legendre.leggauss(int(order))
        mid = 0.5 * (lo + hi)
        hw = 0.5 * (hi - lo)
        nodes_all.append(mid + hw * gx)
        weights_all.append(hw * gw)
    if not nodes_all:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(nodes_all), np.concatenate(weights_all)


def _solve_q_min_m2(mc: np.ndarray, m_min: float) -> np.ndarray:
    """Solve mc * (1 + q)^(1/5) * q^(2/5) = m_min on q in (0, 1]."""
    rhs = m_min / np.maximum(mc, 1e-12)
    q = np.clip((rhs / (1.5 ** 0.2)) ** 2.5, 1e-5, 1.0)
    for _ in range(10):
        f = ((1.0 + q) ** 0.2) * (q ** 0.4) - rhs
        df = 0.2 * ((1.0 + q) ** -0.8) * (q ** 0.4) + 0.4 * ((1.0 + q) ** 0.2) * (q ** -0.6)
        q = np.clip(q - f / df, 1e-7, 1.0)
    return np.where(rhs >= (2.0 ** 0.2), 1.0, q)


def _solve_q_min_m1(mc: np.ndarray, m1_upper: float) -> np.ndarray:
    """Solve mc * (1 + q)^(1/5) * q^(-3/5) = m1_upper on q in (0, 1]."""
    rhs = m1_upper / np.maximum(mc, 1e-12)
    q = np.clip((rhs / (1.5 ** 0.2)) ** (-5.0 / 3.0), 1e-5, 1.0)
    for _ in range(10):
        f = ((1.0 + q) ** 0.2) * (q ** -0.6) - rhs
        df = 0.2 * ((1.0 + q) ** -0.8) * (q ** -0.6) - 0.6 * ((1.0 + q) ** 0.2) * (q ** -1.6)
        q = np.clip(q - f / df, 1e-7, 1.0)
    return np.where(rhs <= (2.0 ** 0.2), 1.0, q)


def _build_mc_segments(
    ln_mc_obs: float,
    lm_lo: float,
    lm_hi: float,
    sig_narrow: float,
    sig_wide: float,
    n_core: int,
    n_wing: int,
) -> List[Tuple[float, float, int]]:
    """Construct geometric multi-scale ln(Mc_det) segments to resolve high-SNR cores & tails."""
    d_max = max(lm_hi - ln_mc_obs, ln_mc_obs - lm_lo, 5.5 * sig_wide)
    radii = [2.5 * sig_narrow]
    while radii[-1] * 3.0 < d_max * 0.85:
        radii.append(radii[-1] * 3.0)
    radii.append(d_max)

    pts = [lm_lo, lm_hi]
    for r in radii:
        if lm_lo < ln_mc_obs - r < lm_hi:
            pts.append(ln_mc_obs - r)
        if lm_lo < ln_mc_obs + r < lm_hi:
            pts.append(ln_mc_obs + r)
    pts = sorted(set(pts))

    segs: List[Tuple[float, float, int]] = []
    core_lo = ln_mc_obs - 2.5 * sig_narrow - 1e-9
    core_hi = ln_mc_obs + 2.5 * sig_narrow + 1e-9
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 1e-8:
            continue
        is_core = (a >= core_lo) and (b <= core_hi)
        segs.append((a, b, int(n_core if is_core else n_wing)))
    return segs


def summarize_2d_grid_posterior(
    H0_grid: np.ndarray, mu_grid: np.ndarray, post_pdf: np.ndarray
) -> Dict[str, Any]:
    """Compute marginals, means, stds, medians, and 68%/90% CIs from normalized 2D PDF."""
    marg_H0 = np.trapezoid(post_pdf, mu_grid, axis=1)
    marg_mu = np.trapezoid(post_pdf, H0_grid, axis=0)
    marg_H0 /= np.trapezoid(marg_H0, H0_grid)
    marg_mu /= np.trapezoid(marg_mu, mu_grid)

    def _stats_1d(g: np.ndarray, p: np.ndarray) -> Dict[str, float]:
        cdf = np.zeros_like(g)
        cdf[1:] = np.cumsum(0.5 * (p[:-1] + p[1:]) * np.diff(g))
        cdf /= cdf[-1]
        q05, q16, q50, q84, q95 = np.interp([0.05, 0.16, 0.50, 0.84, 0.95], cdf, g)
        mean = float(np.trapezoid(g * p, g))
        std = float(np.sqrt(max(np.trapezoid(((g - mean) ** 2) * p, g), 0.0)))
        return {
            "mean": mean,
            "std": std,
            "q05": float(q05),
            "q16": float(q16),
            "median": float(q50),
            "q84": float(q84),
            "q95": float(q95),
            "width68": float(q84 - q16),
            "width90": float(q95 - q05),
        }

    return {
        "marginal_H0": marg_H0,
        "marginal_mu": marg_mu,
        "H0": _stats_1d(H0_grid, marg_H0),
        "mu_m": _stats_1d(mu_grid, marg_mu),
    }


class GridHBI2D:
    """Deterministic 2D Exact Grid Hierarchical Bayesian Inference on Stage A (H0, mu_m).

    Shares the exact fixed-N conditional catalog likelihood with CatalogSimulator:
        L(H0, mu_m | D, N) = P_det(H0, mu_m)^(-N) * prod_i p(x_i, det | H0, mu_m)
    using physical-boundary-aligned Gauss-Legendre integration over (Mc_det, q, dL),
    per-(Mc, q) cubic-spline log-K_obs(ln dL), and exact selection normalization.
    """

    def __init__(
        self,
        cosmo_table: CosmologyTable,
        snr_model: DetectorSNRModel,
        noise_kernel: ObservationNoiseKernel,
        prior: PriorSpec | None = None,
        z_max: float = 4.0,
        n_H0: int = 120,
        n_mu: int = 120,
        n_mc_core: int = 7,
        n_mc_wing: int = 5,
        n_q_nodes: int = 10,
        n_dL_nodes: int = 20,
        n_dL_knots: int = 21,
        n_theta_k: int = 24,
        n_rho_k: int = 12,
        n_m1_bins: int = 321,
    ) -> None:
        self.cosmo = cosmo_table
        self.snr_model = snr_model
        self.noise = noise_kernel
        self.prior = STAGE_PRIORS["stage_a"] if prior is None else prior
        if self.prior.free_names != ("H0", "mu_m"):
            raise ValueError(
                f"GridHBI2D expects free_names=('H0','mu_m'), got {self.prior.free_names}"
            )

        self.z_max = float(z_max)
        self.n_H0 = int(n_H0)
        self.n_mu = int(n_mu)
        self.n_mc_core = int(n_mc_core)
        self.n_mc_wing = int(n_mc_wing)
        self.n_q_nodes = int(n_q_nodes)
        self.n_dL_nodes = int(n_dL_nodes)
        self.n_dL_knots = int(n_dL_knots)
        self.n_theta_k = int(n_theta_k)
        self.n_rho_k = int(n_rho_k)
        self.n_m1_bins = int(n_m1_bins)

        self.H0_grid = np.linspace(float(self.prior.low[0]), float(self.prior.high[0]), self.n_H0)
        self.mu_grid = np.linspace(float(self.prior.low[1]), float(self.prior.high[1]), self.n_mu)
        self.fixed = dict(self.prior.fixed_params)
        self.mass_model = PowerLawPeakMassModel()
        self.z_model = RedshiftRateModel(self.cosmo, z_max=self.z_max)

        # Precompute 1D cosmology lookup tables at reference H0 = 70.0 for fast exact scaling
        self._H0_ref = 70.0
        omega_m = float(self.fixed["omega_m"])
        kappa = float(self.fixed["kappa"])
        xi0 = float(self.fixed["xi0"])
        self._z_tab = np.linspace(0.0, self.z_max, 4001, dtype=np.float64)
        self._dL_ref_tab = self.cosmo.d_L_gw(
            self._z_tab, H0=self._H0_ref, omega_m=omega_m, xi0=xi0
        )
        ddL_ref_tab = np.abs(
            self.cosmo.ddL_gw_dz(self._z_tab, H0=self._H0_ref, omega_m=omega_m, xi0=xi0)
        )
        pz_tab = self.z_model.pdf(self._z_tab, omega_m=omega_m, kappa=kappa)
        self._pz_over_1pz_ddL_ref = pz_tab / ((1.0 + self._z_tab) * ddL_ref_tab)

        # Precompute P_det(H0, mu_m) deterministically on (n_H0, n_mu)
        self.p_det_grid = self._build_pdet_grid()

    def _build_pdet_grid(
        self, n_z: int = 56, n_m1: int = 56, n_q: int = 16, n_theta: int = 16
    ) -> np.ndarray:
        alpha = float(self.fixed["alpha"])
        kappa = float(self.fixed["kappa"])
        lam = float(self.fixed["lambda_peak"])
        sig_m = float(self.fixed["sigma_m"])
        m_min = float(self.fixed["m_min"])
        m_max = float(self.fixed["m_max"])
        delta_m = float(self.fixed["delta_m"])
        beta_q = float(self.fixed["beta_q"])
        omega_m = float(self.fixed["omega_m"])
        xi0 = float(self.fixed["xi0"])

        gx_z, gw_z = np.polynomial.legendre.leggauss(n_z)
        z_nodes = 0.5 * self.z_max * (1.0 + gx_z)
        z_w = 0.5 * self.z_max * gw_z * self.z_model.pdf(z_nodes, omega_m=omega_m, kappa=kappa)

        gx_m, gw_m = np.polynomial.legendre.leggauss(n_m1)
        m1_nodes = 0.5 * (m_max - m_min) * gx_m + 0.5 * (m_max + m_min)
        m1_base_w = 0.5 * (m_max - m_min) * gw_m

        gx_q, gw_q = np.polynomial.legendre.leggauss(n_q)
        q_lo = m_min / m1_nodes[:, None]
        q_hw = 0.5 * (1.0 - q_lo)
        q_nodes = 0.5 * (1.0 + q_lo) + q_hw * gx_q[None, :]
        q_w = q_hw * gw_q[None, :] * conditional_q_pdf(q_nodes, m1_nodes[:, None], m_min, beta_q)

        mc_src_mq = chirp_mass(m1_nodes[:, None], q_nodes)  # (M, Q)
        mc_det = (1.0 + z_nodes[:, None, None]) * mc_src_mq[None, :, :]  # (Z, M, Q)
        q_b = np.broadcast_to(q_nodes[None, :, :], mc_det.shape)
        zq_w = z_w[:, None, None] * q_w[None, :, :]  # (Z, M, Q)

        # Evaluate W(H0, m1) on <= 61 H0 knots and cubic-spline to H0_grid (< 1e-6 error)
        if self.n_H0 <= 61:
            h0_knots = self.H0_grid
        else:
            h0_knots = np.linspace(self.H0_grid[0], self.H0_grid[-1], 61)
        W_knots = np.empty((h0_knots.size, n_m1), dtype=np.float64)
        for ih, h0 in enumerate(h0_knots):
            dL_z = self.cosmo.d_L_gw(z_nodes, H0=float(h0), omega_m=omega_m, xi0=xi0)
            pdet = self.snr_model.p_det(mc_det, q_b, dL_z[:, None, None], n_theta=n_theta)
            W_knots[ih] = np.sum(pdet * zq_w, axis=(0, 2))
        W_mat = (
            W_knots
            if self.n_H0 <= 61
            else CubicSpline(h0_knots, W_knots, axis=0)(self.H0_grid)
        )

        # Matrix of m1 PDF * GL quadrature weight across all mu_m in mu_grid: shape (n_mu, n_m1)
        m1_pdf_mat = np.empty((self.n_mu, n_m1), dtype=np.float64)
        for im, mu in enumerate(self.mu_grid):
            pdf = self.mass_model.pdf_m1(
                m1_nodes,
                alpha=alpha,
                m_min=m_min,
                m_max=m_max,
                lambda_peak=lam,
                mu_m=float(mu),
                sigma_m=sig_m,
                delta_m=delta_m,
            )
            m1_pdf_mat[im] = pdf * m1_base_w

        return W_mat @ m1_pdf_mat.T  # (n_H0, n_mu)

    def _build_event_mq_grid(
        self,
        ln_mc_obs: float,
        q_obs: float,
        mc_phys_lo: float,
        mc_phys_hi: float,
        m_min: float,
        m_max: float,
        sig_mc_wide: float,
        sig_q_wide: float,
        sig_mc_narrow: float,
        sig_q_narrow: float,
        expand_tail: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct boundary-aligned 2D GL nodes (Mc_det, q) for one event."""
        n_sigma_mc = 8.0 if expand_tail else 5.5
        lm_lo = max(np.log(mc_phys_lo), ln_mc_obs - n_sigma_mc * sig_mc_wide)
        lm_hi = min(np.log(mc_phys_hi), ln_mc_obs + n_sigma_mc * sig_mc_wide)
        if lm_hi <= lm_lo + 1e-7:
            lm_lo = np.log(mc_phys_lo)
            lm_hi = min(np.log(mc_phys_hi), max(lm_lo + 1e-4, ln_mc_obs + 8.0 * sig_mc_wide))

        segs = _build_mc_segments(
            ln_mc_obs,
            lm_lo,
            lm_hi,
            sig_narrow=sig_mc_narrow,
            sig_wide=sig_mc_wide,
            n_core=self.n_mc_core,
            n_wing=self.n_mc_wing,
        )
        lm_nodes, lm_w = _piecewise_gl_nodes_weights(segs)
        mc_nodes = np.exp(lm_nodes)
        mc_w = lm_w * mc_nodes  # d(Mc_det) = Mc_det d(ln Mc_det)

        q_lo_floor = 0.01 if expand_tail else max(0.01, q_obs - 5.5 * sig_q_wide)
        q_hi_ceil = 1.0 if expand_tail else min(1.0, q_obs + 5.5 * sig_q_wide)
        q_lo_vec = np.maximum(
            np.maximum(
                _solve_q_min_m2(mc_nodes, m_min),
                _solve_q_min_m1(mc_nodes, (1.0 + self.z_max) * m_max),
            ),
            q_lo_floor,
        )
        q_hi_vec = np.full_like(mc_nodes, q_hi_ceil)

        mc_list, q_list, wmq_list = [], [], []
        for m_val, mw_val, qlo, qhi in zip(mc_nodes, mc_w, q_lo_vec, q_hi_vec):
            if qhi - qlo <= 1e-7:
                continue
            qc_lo = np.clip(q_obs - 2.5 * sig_q_narrow, qlo, qhi)
            qc_hi = np.clip(q_obs + 2.5 * sig_q_narrow, qlo, qhi)
            if (qc_hi - qc_lo) < 0.5 * (qhi - qlo) and (qc_hi - qc_lo) > 1e-6:
                q_segs = []
                n_qc = max(5, self.n_q_nodes // 2 + 1)
                n_qw = max(3, (self.n_q_nodes - n_qc) // 2)
                if qc_lo - qlo > 1e-7:
                    q_segs.append((qlo, qc_lo, n_qw))
                q_segs.append((qc_lo, qc_hi, n_qc))
                if qhi - qc_hi > 1e-7:
                    q_segs.append((qc_hi, qhi, n_qw))
                qn, qw = _piecewise_gl_nodes_weights(q_segs)
            else:
                qn, qw = _piecewise_gl_nodes_weights([(qlo, qhi, self.n_q_nodes)])
            mc_list.append(np.full_like(qn, m_val))
            q_list.append(qn)
            wmq_list.append(mw_val * qw)

        if not mc_list:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        return np.concatenate(mc_list), np.concatenate(q_list), np.concatenate(wmq_list)

    def _build_catalog_quadrature_nodes(self, x_obs: np.ndarray) -> Dict[str, Any]:
        """Construct boundary-aligned 2D (Mc_det, q) nodes & per-(Mc, q) cubic-spline K_obs(ln dL)."""
        n_ev = x_obs.shape[0]
        m_min = float(self.fixed["m_min"])
        m_max = float(self.fixed["m_max"])

        mc_phys_lo = m_min * (2.0 ** -0.2) * (1.0 + 1e-9)
        mc_phys_hi = (1.0 + self.z_max) * m_max * (2.0 ** -0.2)
        sig_mc_wide = float(self.noise.sigma_ln_mc(self.snr_model.rho_th))
        sig_q_wide = float((self.noise.cfg.c_q / self.snr_model.rho_th) * np.sqrt(0.55))
        u_knots = np.linspace(0.0, 1.0, self.n_dL_knots)

        ev_id_l, mc_l, q_l, wmq_l, g_l = [], [], [], [], []
        zplo_l, zphi_l, llo_l, lhi_l, lobs_l, sig_l, c_l = [], [], [], [], [], [], []

        for i in range(n_ev):
            ln_mc_obs, q_obs, ln_dL_obs, sig_dL = [float(v) for v in x_obs[i]]
            rho_face0 = float(
                self.snr_model.optimal_snr(np.exp(ln_mc_obs), q_obs, np.exp(ln_dL_obs), 1.0)
            )
            sig_mc_narrow = float(self.noise.sigma_ln_mc(max(self.snr_model.rho_th, rho_face0)))
            sig_q_narrow = float(self.noise.sigma_q(q_obs, max(self.snr_model.rho_th, rho_face0)))

            mc_mq, q_mq, w_mq = self._build_event_mq_grid(
                ln_mc_obs,
                q_obs,
                mc_phys_lo,
                mc_phys_hi,
                m_min,
                m_max,
                sig_mc_wide,
                sig_q_wide,
                sig_mc_narrow,
                sig_q_narrow,
                expand_tail=False,
            )
            if mc_mq.size == 0:
                mc_mq, q_mq, w_mq = self._build_event_mq_grid(
                    ln_mc_obs,
                    q_obs,
                    mc_phys_lo,
                    mc_phys_hi,
                    m_min,
                    m_max,
                    sig_mc_wide,
                    sig_q_wide,
                    sig_mc_narrow,
                    sig_q_narrow,
                    expand_tail=True,
                )
            if mc_mq.size == 0:
                continue

            g_mq = ((1.0 + q_mq) ** 0.2) / (q_mq ** 0.6)
            z_phys_lo = np.maximum(0.0, mc_mq * g_mq / m_max - 1.0)
            z_phys_hi = np.minimum(self.z_max, mc_mq * q_mq * g_mq / m_min - 1.0)

            rho_at_1 = self.snr_model.optimal_snr(
                mc_mq, q_mq, np.ones_like(mc_mq), np.ones_like(mc_mq)
            )
            ln_dL_snr_max = np.log(
                np.maximum(rho_at_1 / max(self.snr_model.rho_th - 5.8, 0.5), 1e-6)
            )

            ldl_lo_pq = np.full_like(mc_mq, ln_dL_obs - 5.5 * sig_dL)
            ldl_hi_pq = np.minimum(ln_dL_obs + 5.5 * sig_dL, ln_dL_snr_max)
            valid_pq = (ldl_hi_pq - ldl_lo_pq) > 1e-6
            if not np.any(valid_pq):
                ldl_hi_pq = np.maximum(ldl_hi_pq, ldl_lo_pq + 1e-3)
                valid_pq = np.ones_like(mc_mq, dtype=bool)

            mc_mq = mc_mq[valid_pq]
            q_mq = q_mq[valid_pq]
            w_mq = w_mq[valid_pq]
            g_mq = g_mq[valid_pq]
            z_phys_lo = z_phys_lo[valid_pq]
            z_phys_hi = z_phys_hi[valid_pq]
            ldl_lo_pq = ldl_lo_pq[valid_pq]
            ldl_hi_pq = ldl_hi_pq[valid_pq]

            ldl_grid = ldl_lo_pq[:, None] + (ldl_hi_pq - ldl_lo_pq)[:, None] * u_knots[None, :]
            dl_grid = np.exp(ldl_grid)
            k_vals = self.noise.k_obs(
                x_obs[i][None, :],
                mc_mq[:, None],
                q_mq[:, None],
                dl_grid,
                snr_model=self.snr_model,
                n_theta=self.n_theta_k,
                n_rho=self.n_rho_k,
            )
            # Factor out exact analytical N(ln dL_obs | ln dL, sig_dL) so residual varies slowly
            lp_dl_k = (
                -0.5 * np.log(2.0 * np.pi)
                - np.log(sig_dL)
                - 0.5 * (((ln_dL_obs - ldl_grid) / sig_dL) ** 2)
            )
            log_kt = np.log(np.maximum(k_vals * np.exp(-lp_dl_k), 1e-300))
            spl = CubicSpline(u_knots, log_kt, axis=1, bc_type="not-a-knot")
            c_arr = np.transpose(spl.c, (2, 1, 0)).copy()  # (P, K-1, 4)

            ev_id_l.append(np.full(mc_mq.size, i, dtype=np.int64))
            mc_l.append(mc_mq)
            q_l.append(q_mq)
            wmq_l.append(w_mq)
            g_l.append(g_mq)
            zplo_l.append(z_phys_lo)
            zphi_l.append(z_phys_hi)
            llo_l.append(ldl_lo_pq)
            lhi_l.append(ldl_hi_pq)
            lobs_l.append(np.full_like(mc_mq, ln_dL_obs))
            sig_l.append(np.full_like(mc_mq, sig_dL))
            c_l.append(c_arr)

        if not ev_id_l:
            return {"n_events": n_ev, "n_dL_knots": self.n_dL_knots, "empty": True}

        llo_all = np.concatenate(llo_l)
        lhi_all = np.concatenate(lhi_l)
        return {
            "empty": False,
            "n_events": n_ev,
            "n_dL_knots": self.n_dL_knots,
            "ev_id": np.concatenate(ev_id_l),
            "mc": np.concatenate(mc_l),
            "q": np.concatenate(q_l),
            "w_mq": np.concatenate(wmq_l),
            "g": np.concatenate(g_l),
            "z_phys_lo": np.concatenate(zplo_l),
            "z_phys_hi": np.concatenate(zphi_l),
            "ldl_lo": llo_all,
            "ldl_hi": lhi_all,
            "span": lhi_all - llo_all,
            "ldl_obs": np.concatenate(lobs_l),
            "sig_dL": np.concatenate(sig_l),
            "spline_c": np.concatenate(c_l, axis=0),
        }

    def evaluate_posterior(
        self,
        x_obs: np.ndarray,
        precomputed_nodes: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Evaluate exact 2D posterior over Stage A box for catalog x_obs of shape (N, 4)."""
        t0 = time.perf_counter()
        x_arr = np.asarray(x_obs, dtype=np.float64)
        n_ev = x_arr.shape[0]

        alpha = float(self.fixed["alpha"])
        lam = float(self.fixed["lambda_peak"])
        sig_m = float(self.fixed["sigma_m"])
        m_min = float(self.fixed["m_min"])
        m_max = float(self.fixed["m_max"])
        delta_m = float(self.fixed["delta_m"])
        beta_q = float(self.fixed["beta_q"])

        nodes = (
            self._build_catalog_quadrature_nodes(x_arr)
            if precomputed_nodes is None
            else precomputed_nodes
        )

        log_like = np.full((self.n_H0, self.n_mu), -np.inf, dtype=np.float64)
        if not nodes.get("empty", False):
            ev_id_all = nodes["ev_id"]
            mc_all = nodes["mc"]
            q_all = nodes["q"]
            wmq_all = nodes["w_mq"]
            g_all = nodes["g"]
            zplo_all = nodes["z_phys_lo"]
            zphi_all = nodes["z_phys_hi"]
            llo_all = nodes["ldl_lo"]
            lhi_all = nodes["ldl_hi"]
            span_all = nodes["span"]
            lobs_all = nodes["ldl_obs"]
            sig_all = nodes["sig_dL"]
            c_all = nodes["spline_c"]
            n_kd = int(nodes["n_dL_knots"])
            u_step = 1.0 / float(n_kd - 1)

            dL_plo_ref = np.where(
                zplo_all > 0.0, np.interp(zplo_all, self._z_tab, self._dL_ref_tab), 0.0
            )
            dL_phi_ref = np.interp(zphi_all, self._z_tab, self._dL_ref_tab)
            ln_dL_plo_ref = np.where(dL_plo_ref > 0.0, np.log(np.maximum(dL_plo_ref, 1e-30)), -1e9)
            ln_dL_phi_ref = np.log(np.maximum(dL_phi_ref, 1e-30))

            m1_grid = np.linspace(m_min, m_max, self.n_m1_bins)
            dm1 = float(m1_grid[1] - m1_grid[0])
            z_norm_gauss = np.maximum(
                ndtr((m_max - self.mu_grid) / sig_m) - ndtr((m_min - self.mu_grid) / sig_m),
                1e-300,
            )
            G_mat = np.exp(-0.5 * (((m1_grid[:, None] - self.mu_grid[None, :]) / sig_m) ** 2)) / (
                np.sqrt(2.0 * np.pi) * sig_m * z_norm_gauss[None, :]
            )
            z_m_vec = np.array(
                [
                    self.mass_model._norm_const_scalar(
                        alpha, m_min, m_max, lam, float(mu), sig_m, delta_m
                    )
                    for mu in self.mu_grid
                ],
                dtype=np.float64,
            )

            gx_d, gw_d = np.polynomial.legendre.leggauss(self.n_dL_nodes)
            use_smooth = delta_m > 1e-9

            for ih, h0 in enumerate(self.H0_grid):
                h0_f = float(h0)
                ratio = h0_f / self._H0_ref
                shift = -np.log(ratio)
                ldl_lo = np.maximum(llo_all, ln_dL_plo_ref + shift)
                ldl_hi = np.minimum(lhi_all, ln_dL_phi_ref + shift)
                active = (ldl_hi - ldl_lo) > 1e-8
                if not np.any(active):
                    continue

                a_idx = np.flatnonzero(active)
                a_ev = ev_id_all[a_idx]
                mid = 0.5 * (ldl_lo[a_idx] + ldl_hi[a_idx])
                hw = 0.5 * (ldl_hi[a_idx] - ldl_lo[a_idx])
                ldl_mat = mid[:, None] + hw[:, None] * gx_d[None, :]  # (A, D)
                dL_mat = np.exp(ldl_mat)
                dlw_mat = hw[:, None] * gw_d[None, :] * dL_mat

                u_pos = ((ldl_mat - llo_all[a_idx, None]) / span_all[a_idx, None]) * (n_kd - 1)
                seg = np.clip(np.floor(u_pos).astype(np.int64), 0, n_kd - 2)
                du = (u_pos - seg) * u_step
                ca = c_all[a_idx]
                ar = np.arange(a_idx.size)[:, None]
                log_kt = (
                    ((ca[ar, seg, 0] * du + ca[ar, seg, 1]) * du + ca[ar, seg, 2]) * du
                    + ca[ar, seg, 3]
                )
                lp_dl = (
                    -0.5 * np.log(2.0 * np.pi)
                    - np.log(sig_all[a_idx, None])
                    - 0.5 * (((lobs_all[a_idx, None] - ldl_mat) / sig_all[a_idx, None]) ** 2)
                )
                k_val = np.exp(np.clip(log_kt + lp_dl, -700.0, 50.0))

                z_mat = np.interp(dL_mat * ratio, self._dL_ref_tab, self._z_tab)
                z_fac = np.interp(z_mat, self._z_tab, self._pz_over_1pz_ddL_ref) * ratio

                m1_mat = (mc_all[a_idx, None] * g_all[a_idx, None]) / (1.0 + z_mat)
                q_mat = np.broadcast_to(q_all[a_idx, None], z_mat.shape)
                pq_mat = conditional_q_pdf(q_mat, m1_mat, m_min, beta_q)
                sm_mat = 1.0 if not use_smooth else talbot_thrane_smoothing(m1_mat, m_min, delta_m)

                bw_mat = (
                    (wmq_all[a_idx, None] * g_all[a_idx, None])
                    * dlw_mat
                    * k_val
                    * z_fac
                    * pq_mat
                    * sm_mat
                )
                pl_row = np.sum(
                    (1.0 - lam) * truncated_powerlaw_pdf(m1_mat, alpha, m_min, m_max) * bw_mat,
                    axis=1,
                )
                pl_per_ev = np.bincount(a_ev, weights=pl_row, minlength=n_ev)

                # Linear-hat projection onto fine m1_grid + BLAS matmul over mu_grid
                pos = (m1_mat.ravel() - m_min) / dm1
                k0 = np.clip(np.floor(pos).astype(np.int64), 0, self.n_m1_bins - 2)
                frac = np.clip(pos - k0, 0.0, 1.0)
                f0 = np.repeat(a_ev, self.n_dL_nodes) * self.n_m1_bins + k0
                bw_f = bw_mat.ravel()
                hist_flat = np.bincount(
                    f0, weights=bw_f * (1.0 - frac), minlength=n_ev * self.n_m1_bins
                )
                hist_flat += np.bincount(
                    f0 + 1, weights=bw_f * frac, minlength=n_ev * self.n_m1_bins
                )
                W_ev_m1 = hist_flat.reshape(n_ev, self.n_m1_bins)
                pk_per_ev = lam * (W_ev_m1 @ G_mat)

                ev_int = (pl_per_ev[:, None] + pk_per_ev) / z_m_vec[None, :]
                ok_mu = np.all(ev_int > 0.0, axis=0) & (self.p_det_grid[ih] > 0.0)
                if np.any(ok_mu):
                    log_like[ih, ok_mu] = (
                        np.sum(np.log(ev_int[:, ok_mu]), axis=0)
                        - n_ev * np.log(self.p_det_grid[ih, ok_mu])
                    )

        # Normalize 2D posterior PDF on uniform box prior
        max_ll = np.max(log_like)
        unnorm = np.where(np.isfinite(log_like), np.exp(log_like - max_ll), 0.0)
        norm_const = float(
            np.trapezoid(np.trapezoid(unnorm, self.mu_grid, axis=1), self.H0_grid)
        )
        post_pdf = unnorm / max(norm_const, 1e-300)
        summary = summarize_2d_grid_posterior(self.H0_grid, self.mu_grid, post_pdf)
        elapsed = time.perf_counter() - t0

        return {
            "H0_grid": self.H0_grid,
            "mu_grid": self.mu_grid,
            "log_post": log_like,
            "post_pdf": post_pdf,
            "marginal_H0": summary["marginal_H0"],
            "marginal_mu": summary["marginal_mu"],
            "summary": {"H0": summary["H0"], "mu_m": summary["mu_m"]},
            "elapsed_sec": float(elapsed),
        }

    @staticmethod
    def sample_posterior(
        result: Mapping[str, Any], n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample (n_samples, 2) from a GridHBI2D posterior with uniform cell jitter."""
        H0_g = result["H0_grid"]
        mu_g = result["mu_grid"]
        pdf = result["post_pdf"]
        dH = float(H0_g[1] - H0_g[0])
        dM = float(mu_g[1] - mu_g[0])
        # Cell center average probability
        cell_p = 0.25 * (pdf[:-1, :-1] + pdf[1:, :-1] + pdf[:-1, 1:] + pdf[1:, 1:])
        flat_p = cell_p.ravel()
        flat_p = flat_p / np.sum(flat_p)

        idx = rng.choice(flat_p.size, size=int(n_samples), p=flat_p)
        ih = idx // (mu_g.size - 1)
        im = idx % (mu_g.size - 1)
        h0_s = H0_g[ih] + rng.uniform(0.0, dH, size=int(n_samples))
        mu_s = mu_g[im] + rng.uniform(0.0, dM, size=int(n_samples))
        return np.stack([h0_s, mu_s], axis=-1)


_REFINE_CTX: Dict[str, Any] = {}


def _init_refinement_worker(
    cosmo_table: CosmologyTable,
    snr_model: DetectorSNRModel,
    noise_kernel: ObservationNoiseKernel,
    prior: PriorSpec | None,
    z_max: float,
    resolutions: Tuple[int, int, int],
) -> None:
    _REFINE_CTX["resolutions"] = resolutions
    _REFINE_CTX["engines"] = {
        r: GridHBI2D(
            cosmo_table, snr_model, noise_kernel, prior=prior, z_max=z_max, n_H0=r, n_mu=r
        )
        for r in resolutions
    }


def _eval_refinement_single(args: Tuple[int, np.ndarray]) -> Dict[str, Any]:
    idx, cat = args
    resolutions = _REFINE_CTX["resolutions"]
    engines = _REFINE_CTX["engines"]
    r0, r1, r2 = resolutions
    pre_nodes = engines[r0]._build_catalog_quadrature_nodes(np.asarray(cat, dtype=np.float64))
    res_map = {r: engines[r].evaluate_posterior(cat, precomputed_nodes=pre_nodes) for r in resolutions}
    s0, s1, s2 = (res_map[r]["summary"] for r in resolutions)

    def _rel_diffs(sa: Dict[str, Any], sb: Dict[str, Any]) -> Dict[str, float]:
        diffs: Dict[str, float] = {}
        for p in ("H0", "mu_m"):
            for stat in ("mean", "std", "median", "width68"):
                diffs[f"{p}_{stat}"] = abs(sa[p][stat] - sb[p][stat]) / max(abs(sb[p][stat]), 1e-12)
        return diffs

    return {
        "catalog_idx": idx,
        f"{r0}_to_{r1}": _rel_diffs(s0, s1),
        f"{r1}_to_{r2}": _rel_diffs(s1, s2),
        "elapsed_sec": {str(r): res_map[r]["elapsed_sec"] for r in resolutions},
    }


def run_grid_refinement_audit(
    cosmo_table: CosmologyTable,
    snr_model: DetectorSNRModel,
    noise_kernel: ObservationNoiseKernel,
    catalogs: Sequence[np.ndarray],
    prior: PriorSpec | None = None,
    z_max: float = 4.0,
    resolutions: Tuple[int, int, int] = (60, 120, 240),
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Verify 2D grid convergence across resolutions (e.g. 60 -> 120 -> 240)."""
    r0, r1, r2 = resolutions
    tasks = [(idx, np.asarray(cat, dtype=np.float64)) for idx, cat in enumerate(catalogs)]
    if int(n_workers) > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=int(n_workers),
            initializer=_init_refinement_worker,
            initargs=(cosmo_table, snr_model, noise_kernel, prior, z_max, resolutions),
        ) as ex:
            per_cat = list(ex.map(_eval_refinement_single, tasks))
    else:
        _init_refinement_worker(cosmo_table, snr_model, noise_kernel, prior, z_max, resolutions)
        per_cat = [_eval_refinement_single(t) for t in tasks]

    def _max_over(key: str) -> Dict[str, float]:
        metrics = list(per_cat[0][key].keys())
        return {m: float(max(c[key][m] for c in per_cat)) for m in metrics}

    return {
        "resolutions": list(resolutions),
        "n_catalogs": len(catalogs),
        f"max_rel_err_{r0}_to_{r1}": _max_over(f"{r0}_to_{r1}"),
        f"max_rel_err_{r1}_to_{r2}": _max_over(f"{r1}_to_{r2}"),
        "overall_max_rel_err_finest": float(max(_max_over(f"{r1}_to_{r2}").values())),
        "per_catalog": per_cat,
    }
