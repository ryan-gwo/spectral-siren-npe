"""High-dimensional Hierarchical Bayesian Inference via Deterministic 3D GL + emcee."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import emcee
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr
from scipy.stats import qmc

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi import (
    _build_mc_segments,
    _piecewise_gl_nodes_weights,
    _solve_q_min_m1,
    _solve_q_min_m2,
)
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import (
    PowerLawPeakMassModel,
    PriorSpec,
    PurePowerLawMassModel,
    RedshiftRateModel,
)
from spectral_siren_npe.selection import DetectorSNRModel, FastDeterministicPDet


def _compute_split_rhat(chain: np.ndarray) -> np.ndarray:
    """Compute Gelman-Rubin split R-hat from chain of shape (n_steps, n_walkers, D)."""
    n_steps, n_walkers, d_dim = chain.shape
    half = n_steps // 2
    if half < 4:
        return np.full(d_dim, np.nan, dtype=np.float64)
    c1 = chain[:half, :, :].transpose(1, 0, 2)  # (W, H, D)
    c2 = chain[half : 2 * half, :, :].transpose(1, 0, 2)
    split = np.concatenate([c1, c2], axis=0)  # (2W, H, D)
    means = np.mean(split, axis=1)  # (M, D)
    vars_w = np.var(split, axis=1, ddof=1)  # (M, D)
    w_mean = np.mean(vars_w, axis=0)
    b_var = half * np.var(means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / float(half)) * w_mean + (1.0 / float(half)) * b_var
    return np.sqrt(var_hat / np.maximum(w_mean, 1e-18))


def _summarize_posterior_samples(
    samples: np.ndarray, param_names: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(param_names):
        s = samples[:, j]
        q05, q16, q50, q84, q95 = np.quantile(s, [0.05, 0.16, 0.50, 0.84, 0.95])
        out[str(name)] = {
            "mean": float(np.mean(s)),
            "std": float(np.std(s)),
            "q05": float(q05),
            "q16": float(q16),
            "median": float(q50),
            "q84": float(q84),
            "q95": float(q95),
            "width68": float(q84 - q16),
            "width90": float(q95 - q05),
        }
    return out


class MCMCHBI:
    """High-D Hierarchical Bayesian Inference sharing exact fixed-N likelihood with CatalogSimulator.

    Uses:
    - Lambda-independent physical-boundary-aligned deterministic Gauss-Legendre quadrature over
      (Mc_det, q) and cubic-spline K_obs(ln dL) residual precomputed once per event (zero event
      Monte Carlo variance, immune to m2 >= m_min boundary ESS collapse).
    - Dynamic [ln_dL_plo(Lambda), ln_dL_phi(Lambda)] domain clipping inside the likelihood for
      arbitrary varying (H0, m_min, m_max, delta_m, ...).
    - Deterministic 3D Gauss-Legendre FastDeterministicPDet (zero selection MC variance).
    - emcee differential-evolution ensemble sampler initialized independently via Sobol QMC.
    """

    def __init__(
        self,
        cosmo_table: CosmologyTable,
        snr_model: DetectorSNRModel,
        noise_kernel: ObservationNoiseKernel,
        prior: PriorSpec,
        z_max: float = 4.0,
        n_mc_core: int = 6,
        n_mc_wing: int = 3,
        n_q_nodes: int = 7,
        n_dL_nodes: int = 12,
        n_dL_knots: int = 19,
        n_theta_k: int = 20,
        n_rho_k: int = 12,
        n_is_samples: int = 1536,  # Kept for API backward compatibility; deterministic GL used
        interpolate_variable_cosmology: bool = False,
    ) -> None:
        self.cosmo = cosmo_table
        self.snr_model = snr_model
        self.noise = noise_kernel
        self.prior = prior
        self.z_max = float(z_max)
        self.n_mc_core = int(n_mc_core)
        self.n_mc_wing = int(n_mc_wing)
        self.n_q_nodes = int(n_q_nodes)
        self.n_dL_nodes = int(n_dL_nodes)
        self.n_dL_knots = int(n_dL_knots)
        self.n_theta_k = int(n_theta_k)
        self.n_rho_k = int(n_rho_k)
        self.n_is_samples = int(n_is_samples)
        self.interpolate_variable_cosmology = interpolate_variable_cosmology

        if prior.mass_model == "pl_peak":
            self.mass_model = PowerLawPeakMassModel()
        elif prior.mass_model == "pure_pl":
            self.mass_model = PurePowerLawMassModel()
        else:
            raise ValueError(f"MCMCHBI supports pl_peak or pure_pl, got {prior.mass_model}")

        self.z_model = RedshiftRateModel(cosmo_table, z_max=self.z_max)
        self.pdet_engine = FastDeterministicPDet(
            cosmo_table, snr_model, z_max=self.z_max, mass_model_name=prior.mass_model
        )

        # Widest physical mass envelope across the stage prior
        if "m_min" in self.prior.free_names:
            self._m_min_floor = float(self.prior.low[list(self.prior.free_names).index("m_min")])
        else:
            self._m_min_floor = float(self.prior.fixed_params.get("m_min", 5.0))
        if "m_max" in self.prior.free_names:
            self._m_max_ceil = float(self.prior.high[list(self.prior.free_names).index("m_max")])
        else:
            self._m_max_ceil = float(self.prior.fixed_params.get("m_max", 85.0))

        # Cosmology tables at H0=70, omega_m=0.315, xi0=1.0
        self._H0_ref = 70.0
        self._z_tab = np.linspace(0.0, self.z_max, 4001, dtype=np.float64)
        self._dL_ref_tab = self.cosmo.d_L_gw(self._z_tab, H0=self._H0_ref, omega_m=0.315, xi0=1.0)

        # O(1) uniform-in-ln(dL) inverse lookup for fast evaluation inside likelihood
        z_dense = np.linspace(0.0, self.z_max, 8001, dtype=np.float64)
        dL_dense = self.cosmo.d_L_gw(z_dense, H0=self._H0_ref, omega_m=0.315, xi0=1.0)
        self._dL_ref_max = float(dL_dense[-1])
        self._dL_ref_min = max(float(dL_dense[1]), 1e-3)
        self._ln_dL_min = float(np.log(self._dL_ref_min))
        self._ln_dL_max = float(np.log(self._dL_ref_max))
        self._n_unif = 2048
        self._inv_d_ln_dL = float(self._n_unif - 1) / (self._ln_dL_max - self._ln_dL_min)
        ln_dL_unif = np.linspace(self._ln_dL_min, self._ln_dL_max, self._n_unif)
        z_unif = np.interp(np.exp(ln_dL_unif), dL_dense, z_dense)
        ddL_unif = np.abs(self.cosmo.ddL_gw_dz(z_unif, H0=self._H0_ref, omega_m=0.315, xi0=1.0))
        dVc_unif = self.cosmo.dVc_dz_tilde(z_unif, 0.315)
        self._z_unif = z_unif
        self._geo_fac_unif = dVc_unif / ((1.0 + z_unif) * np.maximum(ddL_unif, 1e-18))

        gx_z, gw_z = np.polynomial.legendre.leggauss(96)
        self._z_gl_nodes = 0.5 * self.z_max * (1.0 + gx_z)
        self._dVc_gl_w = 0.5 * self.z_max * gw_z * self.cosmo.dVc_dz_tilde(self._z_gl_nodes, 0.315)
        self._log1p_z_gl = np.log1p(self._z_gl_nodes)
        self._gx_d, self._gw_d = np.polynomial.legendre.leggauss(self.n_dL_nodes)

    def _build_event_mq_grid(
        self,
        ln_mc_obs: float,
        q_obs: float,
        mc_phys_lo: float,
        mc_phys_hi: float,
        m_min_floor: float,
        m_max_ceil: float,
        sig_mc_wide: float,
        sig_q_wide: float,
        sig_mc_narrow: float,
        sig_q_narrow: float,
        expand_tail: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_sigma_mc = 8.0 if expand_tail else 5.5
        lm_lo = max(np.log(mc_phys_lo), ln_mc_obs - n_sigma_mc * sig_mc_wide)
        lm_hi = min(np.log(mc_phys_hi), ln_mc_obs + n_sigma_mc * sig_mc_wide)
        if lm_hi <= lm_lo + 1e-7:
            lm_lo = np.log(mc_phys_lo)
            lm_hi = min(np.log(mc_phys_hi), max(lm_lo + 1e-4, ln_mc_obs + 8.0 * sig_mc_wide))

        segs = _build_mc_segments(
            ln_mc_obs, lm_lo, lm_hi,
            sig_narrow=sig_mc_narrow, sig_wide=sig_mc_wide,
            n_core=self.n_mc_core, n_wing=self.n_mc_wing,
        )
        lm_nodes, lm_w = _piecewise_gl_nodes_weights(segs)
        mc_nodes = np.exp(lm_nodes)
        mc_w = lm_w * mc_nodes

        q_lo_floor = 0.01 if expand_tail else max(0.01, q_obs - 5.5 * sig_q_wide)
        q_hi_ceil = 1.0 if expand_tail else min(1.0, q_obs + 5.5 * sig_q_wide)
        q_lo_vec = np.maximum(
            np.maximum(
                _solve_q_min_m2(mc_nodes, m_min_floor),
                _solve_q_min_m1(mc_nodes, (1.0 + self.z_max) * m_max_ceil),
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
                n_qc = max(4, self.n_q_nodes // 2 + 1)
                n_qw = max(2, (self.n_q_nodes - n_qc) // 2)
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
            return np.empty(0), np.empty(0), np.empty(0)
        return np.concatenate(mc_list), np.concatenate(q_list), np.concatenate(wmq_list)

    def precompute_event_nodes(self, x_obs: np.ndarray) -> Dict[str, Any]:
        """Construct Lambda-independent boundary-aligned (Mc_det, q) GL nodes & K_obs splines."""
        x_arr = np.asarray(x_obs, dtype=np.float64)
        n_ev = x_arr.shape[0]
        m_min_fl = self._m_min_floor
        m_max_ce = self._m_max_ceil

        mc_phys_lo = m_min_fl * (2.0 ** -0.2) * (1.0 + 1e-9)
        mc_phys_hi = (1.0 + self.z_max) * m_max_ce * (2.0 ** -0.2)
        sig_mc_wide = float(self.noise.sigma_ln_mc(self.snr_model.rho_th))
        sig_q_wide = float((self.noise.cfg.c_q / self.snr_model.rho_th) * np.sqrt(0.55))
        u_knots = np.linspace(0.0, 1.0, self.n_dL_knots)

        ev_id_l, mc_l, q_l, wmq_l, g_l = [], [], [], [], []
        llo_l, lhi_l, lobs_l, sig_l, c_l = [], [], [], [], []

        for i in range(n_ev):
            ln_mc_obs, q_obs, ln_dL_obs, sig_dL = [float(v) for v in x_arr[i]]
            rho_face0 = float(
                self.snr_model.optimal_snr(np.exp(ln_mc_obs), q_obs, np.exp(ln_dL_obs), 1.0)
            )
            sig_mc_narrow = float(self.noise.sigma_ln_mc(max(self.snr_model.rho_th, rho_face0)))
            sig_q_narrow = float(self.noise.sigma_q(q_obs, max(self.snr_model.rho_th, rho_face0)))

            mc_mq, q_mq, w_mq = self._build_event_mq_grid(
                ln_mc_obs, q_obs, mc_phys_lo, mc_phys_hi, m_min_fl, m_max_ce,
                sig_mc_wide, sig_q_wide, sig_mc_narrow, sig_q_narrow, expand_tail=False,
            )
            if mc_mq.size == 0:
                mc_mq, q_mq, w_mq = self._build_event_mq_grid(
                    ln_mc_obs, q_obs, mc_phys_lo, mc_phys_hi, m_min_fl, m_max_ce,
                    sig_mc_wide, sig_q_wide, sig_mc_narrow, sig_q_narrow, expand_tail=True,
                )
            if mc_mq.size == 0:
                continue

            g_mq = ((1.0 + q_mq) ** 0.2) / (q_mq ** 0.6)
            rho_at_1 = self.snr_model.optimal_snr(mc_mq, q_mq, np.ones_like(mc_mq), np.ones_like(mc_mq))
            ln_dL_snr_max = np.log(np.maximum(rho_at_1 / max(self.snr_model.rho_th - 5.8, 0.5), 1e-6))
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
            ldl_lo_pq = ldl_lo_pq[valid_pq]
            ldl_hi_pq = ldl_hi_pq[valid_pq]

            ldl_grid = ldl_lo_pq[:, None] + (ldl_hi_pq - ldl_lo_pq)[:, None] * u_knots[None, :]
            k_vals = self.noise.k_obs(
                x_arr[i][None, :], mc_mq[:, None], q_mq[:, None], np.exp(ldl_grid),
                snr_model=self.snr_model, n_theta=self.n_theta_k, n_rho=self.n_rho_k,
            )
            lp_dl_k = -0.5 * np.log(2.0 * np.pi) - np.log(sig_dL) - 0.5 * (((ln_dL_obs - ldl_grid) / sig_dL) ** 2)
            log_kt = np.log(np.maximum(k_vals * np.exp(-lp_dl_k), 1e-300))
            spl = CubicSpline(u_knots, log_kt, axis=1, bc_type="not-a-knot")

            ev_id_l.append(np.full(mc_mq.size, i, dtype=np.int64))
            mc_l.append(mc_mq)
            q_l.append(q_mq)
            wmq_l.append(w_mq)
            g_l.append(g_mq)
            llo_l.append(ldl_lo_pq)
            lhi_l.append(ldl_hi_pq)
            lobs_l.append(np.full_like(mc_mq, ln_dL_obs))
            sig_l.append(np.full_like(mc_mq, sig_dL))
            c_l.append(np.transpose(spl.c, (2, 1, 0)).copy())

        if not ev_id_l:
            return {"empty": True, "n_events": n_ev, "n_dL_knots": self.n_dL_knots}

        mc_all = np.concatenate(mc_l)
        q_all = np.concatenate(q_l)
        g_all = np.concatenate(g_l)
        wmq_all = np.concatenate(wmq_l)
        llo_all = np.concatenate(llo_l)
        lhi_all = np.concatenate(lhi_l)
        return {
            "empty": False,
            "n_events": n_ev,
            "n_dL_knots": self.n_dL_knots,
            "ev_id": np.concatenate(ev_id_l),
            "mc": mc_all,
            "q": q_all,
            "g": g_all,
            "mc_g": mc_all * g_all,
            "wmq_g": wmq_all * g_all,
            "ldl_lo": llo_all,
            "ldl_hi": lhi_all,
            "span": lhi_all - llo_all,
            "ldl_obs": np.concatenate(lobs_l),
            "sig_dL": np.concatenate(sig_l),
            "spline_c": np.concatenate(c_l, axis=0),
        }

    def precompute_event_samples(self, x_obs: np.ndarray, seed: int = 42) -> Dict[str, Any]:
        """Alias for precompute_event_nodes (retained for interface symmetry)."""
        return self.precompute_event_nodes(x_obs)

    def _fast_pdf_m1_q_flat(
        self, m1: np.ndarray, q: np.ndarray, params: Mapping[str, float]
    ) -> np.ndarray:
        """Allocation-minimized flat-1D mass PDF evaluation identical to MassModel.pdf_m1_q."""
        alpha = float(params["alpha"])
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))
        delta_m = float(params.get("delta_m", 0.0))
        beta_q = float(params.get("beta_q", 1.1))
        lam = float(params.get("lambda_peak", 0.04)) if self.prior.mass_model == "pl_peak" else 0.0
        mu_m = float(params.get("mu_m", 35.0))
        sigma_m = float(params.get("sigma_m", 3.5))

        gamma1 = 1.0 - alpha
        lr_m = np.log(m_max / m_min)
        xm = gamma1 * lr_m
        fac_m = (1.0 + 0.5 * xm + (xm * xm) / 6.0 + (xm ** 3) / 24.0) if abs(xm) < 1e-6 else (np.expm1(xm) / xm)
        inv_pl = 1.0 / (m_min * lr_m * fac_m)

        if lam > 0.0:
            z_g = max(ndtr((m_max - mu_m) / sigma_m) - ndtr((m_min - mu_m) / sigma_m), 1e-300)
            inv_gauss = 1.0 / (np.sqrt(2.0 * np.pi) * sigma_m * z_g)
        else:
            inv_gauss = 0.0

        z_smooth = (
            1.0
            if delta_m <= 1e-9
            else self.mass_model._norm_const_scalar(alpha, m_min, m_max, lam, mu_m, sigma_m, delta_m)
        )

        pl_val = np.exp((-alpha) * np.log(m1 / m_min)) * inv_pl
        if lam <= 0.0:
            pm1 = pl_val
        else:
            pk_val = np.exp(-0.5 * (((m1 - mu_m) / sigma_m) ** 2)) * inv_gauss
            pm1 = (1.0 - lam) * pl_val + lam * pk_val

        if delta_m > 1e-9:
            mp = m1 - m_min
            below_dm = (mp > 0.0) & (mp < delta_m)
            if np.any(below_dm):
                mp_m = mp[below_dm]
                expo = np.clip(delta_m / mp_m + delta_m / (mp_m - delta_m), -700.0, 700.0)
                sm = np.ones_like(m1)
                sm[below_dm] = 1.0 / (1.0 + np.exp(expo))
                sm[mp <= 0.0] = 0.0
                pm1 = pm1 * sm
            pm1 = pm1 / z_smooth

        q_min = np.clip(m_min / np.maximum(m1, 1e-12), 1e-12, 1.0 - 1e-12)
        b1 = 1.0 + beta_q
        lq = -np.log(q_min)
        xq = b1 * lq
        small = np.abs(xq) < 1e-6
        fac_q = np.empty_like(xq)
        if np.any(small):
            xs = xq[small]
            fac_q[small] = 1.0 - 0.5 * xs + (xs * xs) / 6.0 - (xs ** 3) / 24.0
        pos = (~small) & (xq >= 0.0)
        if np.any(pos):
            fac_q[pos] = -np.expm1(-xq[pos]) / xq[pos]
        neg = (~small) & (xq < 0.0)
        if np.any(neg):
            fac_q[neg] = -np.expm1(-np.clip(xq[neg], -500.0, 0.0)) / xq[neg]
        norm_q = lq * fac_q
        pq = np.where(q >= q_min, np.exp(beta_q * np.log(q)) / norm_q, 0.0)
        return pm1 * pq

    def log_likelihood_and_ess(
        self,
        theta: np.ndarray,
        precomp: Mapping[str, Any],
        return_ess: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate exact deterministic conditional fixed-N log-likelihood."""
        diag_info = {
            "event_integration": "deterministic_boundary_aligned_gl",
            "selection_ess": "inf_deterministic_gl",
            "sigma_lnL": 0.0,
        }
        if precomp.get("empty", False):
            return float("-inf"), diag_info

        params = self.prior.to_param_dict(theta)
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))

        n_ev = int(precomp["n_events"])
        ev_id_all = precomp["ev_id"]
        mc_g_all = precomp["mc_g"]
        q_all = precomp["q"]
        wmq_g_all = precomp["wmq_g"]
        llo_all = precomp["ldl_lo"]
        lhi_all = precomp["ldl_hi"]
        span_all = precomp["span"]
        lobs_all = precomp["ldl_obs"]
        sig_all = precomp["sig_dL"]
        c_all = precomp["spline_c"]
        n_kd = int(precomp["n_dL_knots"])
        u_step = 1.0 / float(n_kd - 1)

        z_plo = np.maximum(0.0, mc_g_all / m_max - 1.0)
        z_phi = np.minimum(self.z_max, mc_g_all * q_all / m_min - 1.0)

        fast_cosmo = (abs(omega_m - 0.315) < 1e-12) and (abs(xi0 - 1.0) < 1e-12)
        if fast_cosmo:
            ratio = H0 / self._H0_ref
            shift = -np.log(ratio)
            dL_plo = np.where(z_plo > 0.0, np.interp(z_plo, self._z_tab, self._dL_ref_tab), 0.0)
            dL_phi = np.where(z_phi > 0.0, np.interp(z_phi, self._z_tab, self._dL_ref_tab), 0.0)
        elif self.interpolate_variable_cosmology:
            # Build a distance inversion table once per parameter vector. The
            # quadratic grid resolves the nearby sources and the far tail.
            z_nodes = self.z_max * np.linspace(0.0, 1.0, 8193) ** 2
            dL_nodes = self.cosmo.d_L_gw(z_nodes, H0, omega_m, xi0)
            dL_plo = np.interp(np.maximum(z_plo, 0), z_nodes, dL_nodes)
            dL_phi = np.interp(np.maximum(z_phi, 0), z_nodes, dL_nodes)
            dz = self.cosmo.ddL_gw_dz(z_nodes, H0, omega_m, xi0)
            geometry = self.z_model.pdf(z_nodes, omega_m, kappa) / ((1.0 + z_nodes) * dz)
            shift = 0.0
        else:
            dL_plo = np.where(z_plo > 0.0, self.cosmo.d_L_gw(np.maximum(z_plo, 0.0), H0=H0, omega_m=omega_m, xi0=xi0), 0.0)
            dL_phi = np.where(z_phi > 0.0, self.cosmo.d_L_gw(np.maximum(z_phi, 0.0), H0=H0, omega_m=omega_m, xi0=xi0), 0.0)
            shift = 0.0

        ln_dL_plo = np.where(dL_plo > 0.0, np.log(np.maximum(dL_plo, 1e-30)) + shift, -1e9)
        ln_dL_phi = np.where(dL_phi > 0.0, np.log(np.maximum(dL_phi, 1e-30)) + shift, -1e9)

        ldl_lo = np.maximum(llo_all, ln_dL_plo)
        ldl_hi = np.minimum(lhi_all, ln_dL_phi)
        active = (ldl_hi - ldl_lo) > 1e-8
        if not np.any(active):
            return float("-inf"), diag_info

        a_idx = np.flatnonzero(active)
        a_ev = ev_id_all[a_idx]
        mid = 0.5 * (ldl_lo[a_idx] + ldl_hi[a_idx])
        hw = 0.5 * (ldl_hi[a_idx] - ldl_lo[a_idx])
        ldl_mat = mid[:, None] + hw[:, None] * self._gx_d[None, :]  # (A, D)
        dL_mat = np.exp(ldl_mat)
        dlw_mat = hw[:, None] * self._gw_d[None, :] * dL_mat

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

        if fast_cosmo:
            pos_c = (ldl_mat + np.log(ratio) - self._ln_dL_min) * self._inv_d_ln_dL
            ic = np.clip(pos_c.astype(np.int64), 0, self._n_unif - 2)
            fc = np.clip(pos_c - ic, 0.0, 1.0)
            z_mat = self._z_unif[ic] * (1.0 - fc) + self._z_unif[ic + 1] * fc
            geo_mat = (self._geo_fac_unif[ic] * (1.0 - fc) + self._geo_fac_unif[ic + 1] * fc) * ratio
            z_norm = float(np.sum(self._dVc_gl_w * np.exp((kappa - 1.0) * self._log1p_z_gl)))
            pz_geo = np.exp((kappa - 1.0) * np.log1p(z_mat)) * (geo_mat / z_norm)
        elif self.interpolate_variable_cosmology:
            z_mat = np.interp(dL_mat, dL_nodes, z_nodes)
            pz_geo = np.interp(dL_mat, dL_nodes, geometry)
        else:
            z_mat = np.clip(self.cosmo.z_from_dL_gw(dL_mat, H0=H0, omega_m=omega_m, xi0=xi0), 0.0, self.z_max)
            ddL_mat = np.abs(self.cosmo.ddL_gw_dz(z_mat, H0=H0, omega_m=omega_m, xi0=xi0))
            pz_geo = self.z_model.pdf(z_mat, omega_m=omega_m, kappa=kappa) / ((1.0 + z_mat) * np.maximum(ddL_mat, 1e-18))

        m1_mat = mc_g_all[a_idx, None] / (1.0 + z_mat)
        q_mat = np.broadcast_to(q_all[a_idx, None], z_mat.shape)
        pm_mat = self._fast_pdf_m1_q_flat(m1_mat.ravel(), q_mat.ravel(), params).reshape(z_mat.shape)

        pair_int = wmq_g_all[a_idx] * np.sum(dlw_mat * k_val * pz_geo * pm_mat, axis=1)
        p_ev = np.bincount(a_ev, weights=pair_int, minlength=n_ev)
        if not np.all(p_ev > 0.0):
            return float("-inf"), diag_info

        p_det = self.pdet_engine.p_det(params)
        if not (np.isfinite(p_det) and p_det > 0.0):
            return float("-inf"), diag_info

        ll = float(np.sum(np.log(p_ev)) - n_ev * np.log(p_det))
        return ll, diag_info

    def sample_posterior(
        self,
        x_obs: np.ndarray,
        n_walkers: int | None = None,
        n_burn: int = 400,
        n_steps: int = 800,
        thin: int = 1,
        is_seed: int = 42,
        mcmc_seed: int = 101,
        precomp: Mapping[str, Any] | None = None,
        max_saved_samples: int = 4000,
    ) -> Dict[str, Any]:
        """Run emcee ensemble MCMC initialized independently via Sobol QMC screening."""
        t0 = time.perf_counter()
        d_dim = len(self.prior.free_names)
        if n_walkers is None:
            nw = max(24, 4 * d_dim)
            n_walkers = nw + (nw % 2)
        n_walkers = int(n_walkers)

        t_p0 = time.perf_counter()
        pre = self.precompute_event_nodes(x_obs) if precomp is None else precomp
        precomp_sec = time.perf_counter() - t_p0

        low = self.prior.low
        high = self.prior.high
        span = high - low

        def _log_prob(th: np.ndarray) -> float:
            if np.any(th < low) or np.any(th > high):
                return float("-inf")
            ll, _ = self.log_likelihood_and_ess(th, pre, return_ess=False)
            return ll

        # Independent Sobol QMC initialization across prior box
        rng = np.random.default_rng(mcmc_seed)
        sobol = qmc.Sobol(d=d_dim, scramble=True, seed=int(mcmc_seed))
        u_sob = sobol.random_base2(m=9)  # 512 points
        cand = low[None, :] + u_sob * span[None, :]
        lps = np.array([_log_prob(cand[k]) for k in range(cand.shape[0])], dtype=np.float64)
        fin_idx = np.flatnonzero(np.isfinite(lps))
        if fin_idx.size < 4:
            extra = rng.uniform(low, high, size=(640, d_dim))
            extra_lp = np.array([_log_prob(extra[k]) for k in range(extra.shape[0])], dtype=np.float64)
            cand = np.concatenate([cand, extra], axis=0)
            lps = np.concatenate([lps, extra_lp], axis=0)
            fin_idx = np.flatnonzero(np.isfinite(lps))

        if fin_idx.size == 0:
            raise RuntimeError("MCMCHBI Sobol initialization found zero finite likelihood points.")

        top_order = fin_idx[np.argsort(lps[fin_idx])[::-1]]
        n_anchors = min(max(4, n_walkers // 4), top_order.size)
        anchors = cand[top_order[:n_anchors]]

        p0 = np.empty((n_walkers, d_dim), dtype=np.float64)
        for w_i in range(n_walkers):
            base = anchors[w_i % n_anchors]
            ok_pt = None
            for scale in (0.025, 0.015, 0.005, 0.0):
                trial = np.clip(
                    base + rng.normal(0.0, scale, size=d_dim) * span,
                    low + 1e-4 * span,
                    high - 1e-4 * span,
                )
                if np.isfinite(_log_prob(trial)):
                    ok_pt = trial
                    break
            p0[w_i] = base if ok_pt is None else ok_pt

        sampler = emcee.EnsembleSampler(
            n_walkers,
            d_dim,
            _log_prob,
            moves=[(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)],
        )
        sampler._random = np.random.mtrand.RandomState(int(mcmc_seed))

        state = sampler.run_mcmc(p0, int(n_burn), progress=False)
        sampler.reset()
        sampler.run_mcmc(state, int(n_steps), progress=False)

        raw_chain = sampler.get_chain()  # (n_steps, n_walkers, D)
        split_rhat = _compute_split_rhat(raw_chain)
        tau = sampler.get_autocorr_time(tol=0, quiet=True)
        tau = np.where(np.isfinite(tau) & (tau > 0.0), tau, float(n_steps))
        mcmc_ess_per_param = (n_walkers * float(n_steps)) / tau
        acc_frac = float(np.mean(sampler.acceptance_fraction))

        flat_chain = sampler.get_chain(flat=True, thin=int(thin))
        if flat_chain.shape[0] > max_saved_samples:
            keep = rng.choice(flat_chain.shape[0], size=int(max_saved_samples), replace=False)
            saved_samples = flat_chain[keep]
        else:
            saved_samples = flat_chain

        farr_diag = {
            "event_integration": "deterministic_boundary_aligned_gl",
            "selection_ess": "inf_deterministic_gl",
            "median_sigma_lnL": 0.0,
            "max_sigma_lnL": 0.0,
        }

        summary = _summarize_posterior_samples(saved_samples, self.prior.free_names)
        elapsed = time.perf_counter() - t0
        return {
            "samples": saved_samples.astype(np.float32),
            "param_names": list(self.prior.free_names),
            "summary": summary,
            "acceptance_fraction": acc_frac,
            "tau": [float(t) for t in tau],
            "mcmc_ess_min": float(np.min(mcmc_ess_per_param)),
            "mcmc_ess_per_param": {
                name: float(val) for name, val in zip(self.prior.free_names, mcmc_ess_per_param)
            },
            "split_rhat": {
                name: float(val) for name, val in zip(self.prior.free_names, split_rhat)
            },
            "farr_diagnostics": farr_diag,
            "n_walkers": n_walkers,
            "n_burn": int(n_burn),
            "n_steps": int(n_steps),
            "mcmc_seed": int(mcmc_seed),
            "precomp_sec": float(precomp_sec),
            "elapsed_sec": float(elapsed),
        }

    def run_repeat_mc_variance_audit(
        self,
        catalogs: Sequence[np.ndarray],
        n_walkers: int | None = None,
        n_burn: int = 400,
        n_steps: int = 800,
        seed_pair: Tuple[int, int] = (101, 202),
    ) -> Dict[str, Any]:
        """Measure independent MCMC chain repeat variance across two MCMC seeds."""
        med_shifts: Dict[str, List[float]] = {p: [] for p in self.prior.free_names}
        w68_diffs: Dict[str, List[float]] = {p: [] for p in self.prior.free_names}
        per_cat = []

        for idx, cat in enumerate(catalogs):
            pre = self.precompute_event_nodes(cat)
            r1 = self.sample_posterior(
                cat, n_walkers=n_walkers, n_burn=n_burn, n_steps=n_steps,
                mcmc_seed=int(seed_pair[0]) + idx, precomp=pre,
            )
            r2 = self.sample_posterior(
                cat, n_walkers=n_walkers, n_burn=n_burn, n_steps=n_steps,
                mcmc_seed=int(seed_pair[1]) + idx, precomp=pre,
            )
            cat_entry: Dict[str, Any] = {"idx": idx}
            for p in self.prior.free_names:
                s1 = r1["summary"][p]
                s2 = r2["summary"][p]
                std_avg = max(0.5 * (s1["std"] + s2["std"]), 1e-6)
                ms = abs(s1["median"] - s2["median"]) / std_avg
                wr = abs(s1["width68"] - s2["width68"]) / max(0.5 * (s1["width68"] + s2["width68"]), 1e-6)
                med_shifts[p].append(ms)
                w68_diffs[p].append(wr)
                cat_entry[p] = {"median_shift_sigma": float(ms), "w68_rel_diff": float(wr)}
            per_cat.append(cat_entry)

        return {
            "n_catalogs": len(catalogs),
            "seed_pair": list(seed_pair),
            "mean_median_shift_sigma": {p: float(np.mean(v)) for p, v in med_shifts.items()},
            "max_median_shift_sigma": {p: float(np.max(v)) for p, v in med_shifts.items()},
            "mean_w68_rel_diff": {p: float(np.mean(v)) for p, v in w68_diffs.items()},
            "per_catalog": per_cat,
        }
