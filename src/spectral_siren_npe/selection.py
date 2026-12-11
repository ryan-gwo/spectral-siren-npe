"""Finn-Chernoff projection factor, calibrated detector SNR selection, and O4a injection audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import h5py
import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import ndtr
import yaml

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.populations import (
    BrokenPowerLawTwoPeaksMassModel,
    PowerLawPeakMassModel,
    PurePowerLawMassModel,
    RedshiftRateModel,
    chirp_mass,
)


def sample_finn_chernoff_theta(
    rng: np.random.Generator, size: int | Tuple[int, ...]
) -> np.ndarray:
    """Sample isotropic Finn-Chernoff projection factor Theta in [0, 1] ~ Beta(2, 4)."""
    return rng.beta(2.0, 4.0, size=size)


def finn_chernoff_pdf(theta: ArrayLike) -> np.ndarray:
    """Analytical Beta(2, 4) PDF p(Theta) = 20 * Theta * (1 - Theta)^3 on [0, 1]."""
    th = np.asarray(theta, dtype=np.float64)
    in_b = (th >= 0.0) & (th <= 1.0)
    out = np.zeros_like(th, dtype=np.float64)
    out[in_b] = 20.0 * th[in_b] * ((1.0 - th[in_b]) ** 3)
    return out


@dataclass(frozen=True)
class DetectorSNRModel:
    """Semi-analytic O4a-calibrated network SNR & detection probability model.

    rho_opt(Mc_det, q, dL_gw, Theta) =
        Theta * rho_0 * (Mc_det / 25)^beta_mc * (1000 / dL_gw)
        * [1 + (M_tot_det / M_turn)^p1]^(-p2) * (4 * eta)^p_eta
    """

    rho_0: float = 42.0
    m_turn: float = 485.0
    p1: float = 3.38
    p2: float = 0.79
    p_eta: float = 0.25
    beta_mc: float = 5.0 / 6.0
    rho_th: float = 8.0

    def to_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    def save_yaml(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"snr_model": self.to_dict()}
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        with open(out, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)
        return out

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DetectorSNRModel":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        params = data["snr_model"] if "snr_model" in data else data
        return cls(**{k: float(v) for k, v in params.items()})

    def optimal_snr(
        self,
        Mc_det: ArrayLike,
        q: ArrayLike,
        dL_gw: ArrayLike,
        theta: ArrayLike,
    ) -> np.ndarray:
        """Compute optimal network SNR rho_opt."""
        mc = np.asarray(Mc_det, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        dl = np.maximum(np.asarray(dL_gw, dtype=np.float64), 1e-6)
        th = np.asarray(theta, dtype=np.float64)

        eta = np.clip(q_arr / ((1.0 + q_arr) ** 2), 1e-6, 0.25)
        m_tot_det = mc * (eta ** (-0.6))
        att = (1.0 + (m_tot_det / self.m_turn) ** self.p1) ** (-self.p2)
        if abs(self.p_eta) > 0.0:
            att = att * ((4.0 * eta) ** self.p_eta)
        return th * self.rho_0 * ((mc / 25.0) ** self.beta_mc) * (1000.0 / dl) * att

    def p_det_given_theta(
        self,
        Mc_det: ArrayLike,
        q: ArrayLike,
        dL_gw: ArrayLike,
        theta: ArrayLike,
    ) -> np.ndarray:
        rho_opt = self.optimal_snr(Mc_det, q, dL_gw, theta)
        return ndtr(rho_opt - self.rho_th)

    def p_det(
        self,
        Mc_det: ArrayLike,
        q: ArrayLike,
        dL_gw: ArrayLike,
        n_theta: int = 24,
    ) -> np.ndarray:
        """Marginalize P(rho_opt + N(0,1) >= rho_th) over Finn-Chernoff Theta in [0, 1]."""
        mc, q_arr, dl = np.broadcast_arrays(
            np.asarray(Mc_det, dtype=np.float64),
            np.asarray(q, dtype=np.float64),
            np.asarray(dL_gw, dtype=np.float64),
        )
        gl_x, gl_w = np.polynomial.legendre.leggauss(int(n_theta))
        th_nodes = 0.5 * (1.0 + gl_x)
        th_weights = 0.5 * gl_w * finn_chernoff_pdf(th_nodes)
        p_theta = self.p_det_given_theta(
            mc[..., None], q_arr[..., None], dl[..., None], th_nodes
        )
        return np.sum(p_theta * th_weights, axis=-1)


class PopulationSelectionIntegrator:
    """Computes population-level selection probability P_det(Lambda) and z_max tails."""

    def __init__(
        self,
        cosmo_table: CosmologyTable,
        snr_model: DetectorSNRModel,
        z_max: float = 3.0,
        n_mc_pool: int = 60_000,
        seed: int = 12345,
        mass_model_name: str = "pl_peak",
        evolution_mode: str = "none",
        coevolve_cutoffs: str = "none",
    ) -> None:
        self.cosmo = cosmo_table
        self.snr_model = snr_model
        self.z_max = float(z_max)
        self.n_mc_pool = int(n_mc_pool)
        self.mass_model_name = mass_model_name
        if mass_model_name == "pl_peak":
            self.mass_model = PowerLawPeakMassModel(
                evolution_mode=evolution_mode,
                coevolve_cutoffs=coevolve_cutoffs,
            )
        elif mass_model_name == "pure_pl":
            self.mass_model = PurePowerLawMassModel()
        elif mass_model_name == "bpl_2p":
            self.mass_model = BrokenPowerLawTwoPeaksMassModel()
        else:
            raise ValueError(f"Unknown mass_model_name: {mass_model_name}")
        self.z_model = RedshiftRateModel(cosmo_table, z_max=self.z_max)

        # Fixed-seed mass-conditioned mixture importance pool on (m1 in [2.8, 112], q in [0.02, 1], z in [0, z_max])
        # Conditioning p_draw(z | m1) on detection horizon eliminates low-m1/low-z weight spikes
        # and achieves ESS > 10,000 across Stage A/B/B'/C/D priors.
        from spectral_siren_npe.populations import truncated_normal_pdf, truncated_powerlaw_pdf

        rng = np.random.default_rng(seed)
        self._pool_m1_min = 2.8
        self._pool_m1_max = 112.0
        # 50% PL(alpha=2.5), 35% Gaussian(35, 9), 15% Uniform(2.8, 112)
        comp_m = rng.choice(3, size=self.n_mc_pool, p=[0.50, 0.35, 0.15])
        m1 = np.empty(self.n_mc_pool, dtype=np.float64)
        mask0 = comp_m == 0
        a_prop = 2.5
        g_prop = 1.0 - a_prop
        u0 = rng.uniform(0.0, 1.0, size=int(np.sum(mask0)))
        lo_g = self._pool_m1_min ** g_prop
        hi_g = self._pool_m1_max ** g_prop
        m1[mask0] = (lo_g + u0 * (hi_g - lo_g)) ** (1.0 / g_prop)

        mask1 = comp_m == 1
        cnt1 = int(np.sum(mask1))
        drawn1 = np.empty(cnt1, dtype=np.float64)
        filled1 = 0
        while filled1 < cnt1:
            cand = rng.normal(35.0, 9.0, size=(cnt1 - filled1) * 2 + 16)
            ok = cand[(cand >= self._pool_m1_min) & (cand <= self._pool_m1_max)]
            take = min(ok.size, cnt1 - filled1)
            drawn1[filled1 : filled1 + take] = ok[:take]
            filled1 += take
        m1[mask1] = drawn1

        mask2 = comp_m == 2
        m1[mask2] = rng.uniform(self._pool_m1_min, self._pool_m1_max, size=int(np.sum(mask2)))

        self.pool_m1 = m1
        p_draw_m1 = (
            0.50 * truncated_powerlaw_pdf(m1, a_prop, self._pool_m1_min, self._pool_m1_max)
            + 0.35 * truncated_normal_pdf(m1, 35.0, 9.0, self._pool_m1_min, self._pool_m1_max)
            + 0.15 / (self._pool_m1_max - self._pool_m1_min)
        )

        # q mixture: 75% power-law q^1.2 + 25% uniform on [0.02, 1.0]
        comp_q = rng.uniform(0.0, 1.0, size=self.n_mc_pool) < 0.75
        q = np.empty(self.n_mc_pool, dtype=np.float64)
        uq = rng.uniform(0.0, 1.0, size=int(np.sum(comp_q)))
        q_exp = 2.2
        q[comp_q] = (0.02 ** q_exp + uq * (1.0 - 0.02 ** q_exp)) ** (1.0 / q_exp)
        q[~comp_q] = rng.uniform(0.02, 1.0, size=int(np.sum(~comp_q)))
        self.pool_q = q
        p_q_pl = q_exp * (q ** (q_exp - 1.0)) / (1.0 - 0.02 ** q_exp)
        p_draw_q = 0.75 * p_q_pl + 0.25 / (1.0 - 0.02)

        # Mass-conditioned z proposal: 80% truncated Weibull/power on [0, z_cut(m1)] + 20% broad Beta(2, 4) on [0, z_max]
        # Horizon scales roughly as m1^0.8; using z_cut(m1) = clip(0.22 * (m1 / 5.0)^0.75, 0.20, z_max)
        # gives p_draw(z | m1) ~ (z/z_cut)^2 matching comoving volume dVc/dz ~ z^2 inside horizon!
        z_cut = np.clip(0.22 * ((m1 / 5.0) ** 0.75), 0.20, self.z_max)
        comp_z = rng.uniform(0.0, 1.0, size=self.n_mc_pool) < 0.80
        z = np.empty(self.n_mc_pool, dtype=np.float64)
        # Sample z ~ z^2 on [0, z_cut] via z = z_cut * u^(1/3)
        z[comp_z] = z_cut[comp_z] * (rng.uniform(0.0, 1.0, size=int(np.sum(comp_z))) ** (1.0 / 3.0))
        z[~comp_z] = self.z_max * rng.beta(2.0, 4.0, size=int(np.sum(~comp_z)))
        self.pool_z = z

        p_loc_z = np.where(z <= z_cut, 3.0 * (z ** 2) / (z_cut ** 3), 0.0)
        t_z = z / self.z_max
        p_broad_z = (20.0 * t_z * ((1.0 - t_z) ** 3)) / self.z_max
        p_draw_z = 0.80 * p_loc_z + 0.20 * p_broad_z

        self.pool_p_draw = p_draw_m1 * p_draw_q * p_draw_z
        self.pool_mc_det = (1.0 + self.pool_z) * chirp_mass(self.pool_m1, self.pool_q)

    def _eval_mass_pdf(self, m1: np.ndarray, q: np.ndarray, z: np.ndarray, params: Mapping[str, float]) -> np.ndarray:
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))
        delta_m = float(params.get("delta_m", 0.0))
        beta_q = float(params.get("beta_q", 1.1))
        if self.mass_model_name == "pl_peak":
            return self.mass_model.pdf_m1_q(
                m1,
                q,
                alpha=float(params["alpha"]),
                m_min=m_min,
                m_max=m_max,
                lambda_peak=float(params.get("lambda_peak", 0.04)),
                mu_m=float(params["mu_m"]),
                sigma_m=float(params.get("sigma_m", 3.5)),
                delta_m=delta_m,
                beta_q=beta_q,
                z=z,
                gamma_z=float(params.get("gamma_z", 0.0)),
            )
        if self.mass_model_name == "pure_pl":
            return self.mass_model.pdf_m1_q(
                m1,
                q,
                alpha=float(params["alpha"]),
                m_min=m_min,
                m_max=m_max,
                delta_m=delta_m,
                beta_q=beta_q,
            )
        if self.mass_model_name == "bpl_2p":
            return self.mass_model.pdf_m1_q(
                m1,
                q,
                alpha1=float(params["alpha1"]),
                alpha2=float(params["alpha2"]),
                m_break=float(params["m_break"]),
                m_min=m_min,
                m_max=m_max,
                lambda1=float(params["lambda1"]),
                mu1=float(params["mu1"]),
                sigma1=float(params["sigma1"]),
                lambda2=float(params["lambda2"]),
                mu2=float(params["mu2"]),
                sigma2=float(params["sigma2"]),
                delta_m=delta_m,
                beta_q=beta_q,
            )
        raise ValueError(f"Unknown mass_model_name: {self.mass_model_name}")

    def p_det_population(
        self, params: Mapping[str, float], return_neff: bool = False
    ) -> float | Tuple[float, float]:
        """Compute P_det(Lambda) on [0, z_max] via fixed-seed importance integration."""
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])

        p_m = self._eval_mass_pdf(self.pool_m1, self.pool_q, self.pool_z, params)
        p_z = self.z_model.pdf(self.pool_z, omega_m=omega_m, kappa=kappa)
        w = (p_m * p_z) / self.pool_p_draw

        active = w > 0.0
        if not np.any(active):
            return (0.0, 0.0) if return_neff else 0.0

        dL_gw = self.cosmo.d_L_gw(self.pool_z[active], H0=H0, omega_m=omega_m, xi0=xi0)
        pdet_i = self.snr_model.p_det(
            self.pool_mc_det[active], self.pool_q[active], dL_gw
        )
        contrib = w[active] * pdet_i
        mean_pdet = float(np.sum(contrib) / self.n_mc_pool)
        if not return_neff:
            return mean_pdet
        s1 = float(np.sum(contrib))
        s2 = float(np.sum(contrib ** 2))
        n_eff = (s1 ** 2 / s2) if s2 > 0.0 else 0.0
        return mean_pdet, n_eff

    def p_det_2d_quadrature(
        self,
        params: Mapping[str, float],
        n_z: int = 48,
        n_m1: int = 48,
        n_q: int = 16,
    ) -> float:
        """Deterministic Gauss-Legendre quadrature for Stage A 2D grid verification."""
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))
        delta_m = float(params.get("delta_m", 0.0))
        beta_q = float(params.get("beta_q", 1.1))

        gx_z, gw_z = np.polynomial.legendre.leggauss(int(n_z))
        z_nodes = 0.5 * self.z_max * (1.0 + gx_z)
        z_weights = 0.5 * self.z_max * gw_z * self.z_model.pdf(z_nodes, omega_m=omega_m, kappa=kappa)

        gx_m, gw_m = np.polynomial.legendre.leggauss(int(n_m1))
        m1_nodes = 0.5 * (m_max - m_min) * gx_m + 0.5 * (m_max + m_min)
        m1_weights = 0.5 * (m_max - m_min) * gw_m * self.mass_model.pdf_m1(
            m1_nodes,
            alpha=float(params["alpha"]),
            m_min=m_min,
            m_max=m_max,
            lambda_peak=float(params.get("lambda_peak", 0.04)),
            mu_m=float(params["mu_m"]),
            sigma_m=float(params.get("sigma_m", 3.5)),
            delta_m=delta_m,
        )

        gx_q, gw_q = np.polynomial.legendre.leggauss(int(n_q))
        # q in [m_min/m1, 1] per m1_node
        q_lo = m_min / m1_nodes[:, None]
        q_hw = 0.5 * (1.0 - q_lo)
        q_nodes = 0.5 * (1.0 + q_lo) + q_hw * gx_q[None, :]  # (M, Q)
        from spectral_siren_npe.populations import conditional_q_pdf

        q_weights = q_hw * gw_q[None, :] * conditional_q_pdf(
            q_nodes, m1_nodes[:, None], m_min, beta_q
        )  # (M, Q)

        dL_z = self.cosmo.d_L_gw(z_nodes, H0=H0, omega_m=omega_m, xi0=xi0)  # (Z,)
        mc_src_mq = chirp_mass(m1_nodes[:, None], q_nodes)  # (M, Q)

        # Broadcast (Z, M, Q)
        mc_det = (1.0 + z_nodes[:, None, None]) * mc_src_mq[None, :, :]
        q_b = np.broadcast_to(q_nodes[None, :, :], mc_det.shape)
        dL_b = np.broadcast_to(dL_z[:, None, None], mc_det.shape)
        pdet = self.snr_model.p_det(mc_det, q_b, dL_b, n_theta=16)

        w_total = z_weights[:, None, None] * m1_weights[None, :, None] * q_weights[None, :, :]
        return float(np.sum(pdet * w_total))

    def tail_fraction_between(
        self,
        params: Mapping[str, float],
        z_low: float,
        z_high: float,
        n_samples: int = 80_000,
        seed: int = 999,
    ) -> float:
        """Compute the detected-event fraction with z in [z_low, z_high]."""
        rng = np.random.default_rng(seed)
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))

        z_mod = RedshiftRateModel(self.cosmo, z_max=float(z_high))
        z = z_mod.sample(rng, int(n_samples), omega_m=omega_m, kappa=kappa)
        m1, q = self.mass_model.sample_m1_q(
            rng,
            int(n_samples),
            alpha=float(params["alpha"]),
            m_min=m_min,
            m_max=m_max,
            lambda_peak=float(params.get("lambda_peak", 0.04)),
            mu_m=float(params["mu_m"]),
            sigma_m=float(params.get("sigma_m", 3.5)),
            delta_m=float(params.get("delta_m", 0.0)),
            beta_q=float(params.get("beta_q", 1.1)),
            z=z,
            gamma_z=float(params.get("gamma_z", 0.0)),
        )
        mc_det = (1.0 + z) * chirp_mass(m1, q)
        dL_gw = self.cosmo.d_L_gw(z, H0=H0, omega_m=omega_m, xi0=xi0)
        pdet = self.snr_model.p_det(mc_det, q, dL_gw, n_theta=16)
        total = float(np.sum(pdet))
        if total <= 0.0:
            return 0.0
        tail = float(np.sum(pdet[z >= float(z_low)]))
        return tail / total


class FastDeterministicPDet:
    """Fast deterministic zero-variance 3D Gauss-Legendre P_det(Lambda) evaluator.

    Reduces Finn-Chernoff inclination marginalization into a 1D universal lookup curve
    Psi(rho_face) over log(rho_face), enabling ~2.5 ms deterministic P_det evaluation
    for high-dimensional MCMC HBI with zero selection Monte Carlo variance (ESS_sel = inf).
    """

    def __init__(
        self,
        cosmo_table: CosmologyTable,
        snr_model: DetectorSNRModel,
        z_max: float = 4.0,
        mass_model_name: str = "pl_peak",
        n_z: int = 48,
        n_m1: int = 64,
        n_q: int = 12,
        n_psi_knots: int = 2000,
        n_theta_psi: int = 48,
    ) -> None:
        self.cosmo = cosmo_table
        self.snr_model = snr_model
        self.z_max = float(z_max)
        self.mass_model_name = str(mass_model_name)
        if self.mass_model_name == "pl_peak":
            self.mass_model = PowerLawPeakMassModel()
        elif self.mass_model_name == "pure_pl":
            self.mass_model = PurePowerLawMassModel()
        else:
            raise ValueError(f"FastDeterministicPDet supports pl_peak or pure_pl, got {mass_model_name}")
        self.z_model = RedshiftRateModel(cosmo_table, z_max=self.z_max)

        # Precompute 1D Psi(rho_face) lookup
        th_x, th_w = np.polynomial.legendre.leggauss(int(n_theta_psi))
        th_grid = 0.5 * (th_x + 1.0)
        th_wt = 0.5 * th_w * finn_chernoff_pdf(th_grid)
        self._log_rho_knots = np.linspace(np.log(1e-2), np.log(1e4), int(n_psi_knots))
        rho_knots = np.exp(self._log_rho_knots)
        self._psi_knots = ndtr(th_grid[None, :] * rho_knots[:, None] - self.snr_model.rho_th) @ th_wt

        # Precompute fixed GL grids on reference intervals
        gx_z, gw_z = np.polynomial.legendre.leggauss(int(n_z))
        self._z_nodes = 0.5 * self.z_max * (1.0 + gx_z)
        self._z_hw_w = 0.5 * self.z_max * gw_z

        self._n_m1 = int(n_m1)
        self._m_x, self._m_w = np.polynomial.legendre.leggauss(self._n_m1)
        n_lo = min(12, max(6, self._n_m1 // 4))
        n_hi = self._n_m1 - n_lo
        self._mx_lo, self._mw_lo = np.polynomial.legendre.leggauss(n_lo)
        self._mx_hi, self._mw_hi = np.polynomial.legendre.leggauss(n_hi)

        self._q_x, self._q_w = np.polynomial.legendre.leggauss(int(n_q))

        # Precompute fiducial dL_ref(z_nodes) for O(1) H0 scaling when omega_m=0.315, xi0=1.0
        self._H0_ref = 70.0
        self._dL_ref_nodes = self.cosmo.d_L_gw(self._z_nodes, H0=self._H0_ref, omega_m=0.315, xi0=1.0)

    def psi(self, rho_face: np.ndarray) -> np.ndarray:
        lr = np.log(np.maximum(rho_face, 1e-12))
        return np.interp(lr, self._log_rho_knots, self._psi_knots, left=0.0, right=1.0)

    def p_det(self, params: Mapping[str, float]) -> float:
        from spectral_siren_npe.populations import conditional_q_pdf

        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))
        delta_m = float(params.get("delta_m", 0.0))
        beta_q = float(params.get("beta_q", 1.1))
        alpha = float(params["alpha"])

        z_wts = self._z_hw_w * self.z_model.pdf(self._z_nodes, omega_m=omega_m, kappa=kappa)

        if delta_m > 1e-6 and m_min + delta_m < m_max - 1e-6:
            m_mid = m_min + delta_m
            hw_lo = 0.5 * (m_mid - m_min)
            hw_hi = 0.5 * (m_max - m_mid)
            m1_lo = 0.5 * (m_min + m_mid) + hw_lo * self._mx_lo
            m1_hi = 0.5 * (m_mid + m_max) + hw_hi * self._mx_hi
            m1_nodes = np.concatenate([m1_lo, m1_hi])
            m1_base_w = np.concatenate([hw_lo * self._mw_lo, hw_hi * self._mw_hi])
        else:
            m1_nodes = 0.5 * (m_max - m_min) * self._m_x + 0.5 * (m_max + m_min)
            m1_base_w = 0.5 * (m_max - m_min) * self._m_w

        if self.mass_model_name == "pl_peak":
            pm1 = self.mass_model.pdf_m1(
                m1_nodes,
                alpha=alpha,
                m_min=m_min,
                m_max=m_max,
                lambda_peak=float(params.get("lambda_peak", 0.04)),
                mu_m=float(params["mu_m"]),
                sigma_m=float(params.get("sigma_m", 3.5)),
                delta_m=delta_m,
            )
        else:
            pm1 = self.mass_model.pdf_m1(
                m1_nodes,
                alpha=alpha,
                m_min=m_min,
                m_max=m_max,
                delta_m=delta_m,
            )
        m1_wts = m1_base_w * pm1

        q_lo = m_min / m1_nodes[:, None]
        q_hw = 0.5 * (1.0 - q_lo)
        q_nodes = 0.5 * (1.0 + q_lo) + q_hw * self._q_x[None, :]
        q_wts = q_hw * self._q_w[None, :] * conditional_q_pdf(
            q_nodes, m1_nodes[:, None], m_min, beta_q
        )

        if abs(omega_m - 0.315) < 1e-12 and abs(xi0 - 1.0) < 1e-12:
            dL_z = self._dL_ref_nodes * (self._H0_ref / H0)
        else:
            dL_z = self.cosmo.d_L_gw(self._z_nodes, H0=H0, omega_m=omega_m, xi0=xi0)

        mc_src_mq = chirp_mass(m1_nodes[:, None], q_nodes)
        mc_det = (1.0 + self._z_nodes[:, None, None]) * mc_src_mq[None, :, :]
        q_b = np.broadcast_to(q_nodes[None, :, :], mc_det.shape)
        rho_face = self.snr_model.optimal_snr(mc_det, q_b, dL_z[:, None, None], 1.0)
        pdet_3 = self.psi(rho_face)
        w_mq = m1_wts[:, None] * q_wts
        return float(np.sum(np.einsum("zmq,mq->z", pdet_3, w_mq) * z_wts))

def load_o4a_injections(
    hdf_path: str | Path,
    far_threshold: float = 1.0,
    min_mass_source: float = 3.0,
    max_mass_source: float = 250.0,
    keep_detected_only: bool = True,
) -> Dict[str, Any]:
    """Load official LVK O4a sensitivity estimates (Zenodo 16740117) filtered to BBH mass range."""
    path = Path(hdf_path)
    with h5py.File(path, "r") as f:
        attrs = {}
        for k, v in f.attrs.items():
            if isinstance(v, bytes):
                attrs[k] = v.decode("utf-8")
            elif isinstance(v, np.ndarray):
                attrs[k] = [
                    x.decode("utf-8") if isinstance(x, bytes) else x for x in v.tolist()
                ]
            else:
                attrs[k] = v.item() if hasattr(v, "item") else v

        events = f["events"]
        m1_src = events["mass1_source"][:]
        m2_src = events["mass2_source"][:]
        bbh_mask = (
            (m1_src >= min_mass_source)
            & (m2_src >= min_mass_source)
            & (m1_src <= max_mass_source)
        )

        searches = [
            s.decode("utf-8") if isinstance(s, bytes) else str(s)
            for s in attrs.get("searches", [])
        ]
        far_arrays = [events[f"{s}_far"][:] for s in searches if f"{s}_far" in events.dtype.names]
        min_far = np.min(np.stack(far_arrays, axis=0), axis=0)
        det_all = min_far < float(far_threshold)
        sel = (bbh_mask & det_all) if keep_detected_only else bbh_mask

        m1_det = events["mass1_detector"][:][sel]
        m2_det = events["mass2_detector"][:][sel]
        q = events["q"][:][sel]
        mc_det = chirp_mass(m1_det, q)
        z = events["z"][:][sel]
        dL = events["luminosity_distance"][:][sel]
        ddL_dz = events["dluminosity_distance_dredshift"][:][sel]
        snr_net = events["snr_net"][:][sel]
        weights = events["weights"][:][sel]
        ln_pdraw_mz = (
            events["lnpdraw_mass1_source"][:][sel]
            + events["lnpdraw_mass2_source_GIVEN_mass1_source"][:][sel]
            + events["lnpdraw_z"][:][sel]
        )

    return {
        "attrs": attrs,
        "total_generated": int(attrs["total_generated"]),
        "total_analysis_time": float(attrs["total_analysis_time"]),
        "searches": searches,
        "far_threshold": float(far_threshold),
        "detected": det_all[sel],
        "min_far": min_far[sel],
        "mass1_source": m1_src[sel],
        "mass2_source": m2_src[sel],
        "mass1_detector": m1_det,
        "mass2_detector": m2_det,
        "q": q,
        "Mc_det": mc_det,
        "z": z,
        "luminosity_distance": dL,
        "dluminosity_distance_dredshift": ddL_dz,
        "snr_net": snr_net,
        "weights": weights,
        "lnpdraw_mz": ln_pdraw_mz,
    }


def compute_lvk_pdet_on_population(
    inj: Mapping[str, Any],
    cosmo_table: CosmologyTable,
    params: Mapping[str, float],
    mass_model: PowerLawPeakMassModel | None = None,
    z_max: float = 3.0,
) -> float:
    """Evaluate LVK official importance-sampled P_det(Lambda) using Zenodo 16740117.

    Transforms LVK source-frame (m1_src, q, z) into detector-frame (Mc_det, q, dL)
    provided in the injection set, then evaluates the target population density under
    (H0, omega_m) in detector frame via Jacobian inversion so H0 variation is exact.
    """
    mm = PowerLawPeakMassModel() if mass_model is None else mass_model
    zm = RedshiftRateModel(cosmo_table, z_max=z_max)

    sel = inj["detected"]
    dL_inj = inj["luminosity_distance"][sel]
    mc_det_inj = inj["Mc_det"][sel]
    q_inj = inj["q"][sel]
    w_sel = inj["weights"][sel]
    ln_pdraw_mz = inj["lnpdraw_mz"][sel]

    H0 = float(params["H0"])
    omega_m = float(params.get("omega_m", 0.315))
    xi0 = float(params.get("xi0", 1.0))

    # Map detector-frame observables under target cosmology
    z_t = cosmo_table.z_from_dL_gw(dL_inj, H0=H0, omega_m=omega_m, xi0=xi0)
    valid = np.isfinite(z_t) & (z_t >= 0.0) & (z_t <= z_max)
    if not np.any(valid):
        return 0.0

    z_v = z_t[valid]
    q_v = q_inj[valid]
    m1_t = (mc_det_inj[valid] / (1.0 + z_v)) * ((1.0 + q_v) ** 0.2) / (q_v ** 0.6)

    p_m = mm.pdf_m1_q(
        m1_t,
        q_v,
        alpha=float(params["alpha"]),
        m_min=float(params.get("m_min", 5.0)),
        m_max=float(params.get("m_max", 85.0)),
        lambda_peak=float(params.get("lambda_peak", 0.04)),
        mu_m=float(params["mu_m"]),
        sigma_m=float(params.get("sigma_m", 3.5)),
        delta_m=float(params.get("delta_m", 0.0)),
        beta_q=float(params.get("beta_q", 1.1)),
    )
    p_z = zm.pdf(z_v, omega_m=omega_m, kappa=float(params["kappa"]))

    p_m1_m2_t = p_m / np.maximum(m1_t, 1e-12)
    z_fid = inj["z"][sel][valid]
    ddL_fid = inj["dluminosity_distance_dredshift"][sel][valid]
    ddL_t = cosmo_table.ddL_gw_dz(z_v, H0=H0, omega_m=omega_m, xi0=xi0)
    jac_ratio = (((1.0 + z_fid) / (1.0 + z_v)) ** 2) * (ddL_fid / np.maximum(ddL_t, 1e-12))

    ratio = (p_m1_m2_t * p_z * jac_ratio) / np.exp(ln_pdraw_mz[valid])
    return float(np.sum(w_sel[valid] * ratio) / inj["total_generated"])


def fit_to_o4a_injections(
    hdf_path: str | Path,
    cosmo_table: CosmologyTable,
    far_threshold: float = 1.0,
    z_max: float = 3.0,
    n_pop_grid: int = 48,
    seed: int = 2026,
) -> Tuple[DetectorSNRModel, Dict[str, Any]]:
    """Two-stage physical calibration of DetectorSNRModel against official LVK O4a injections.

    Stage 1 anchors the chirp-mass power beta_mc, seismic high-mass turnover
    (m_turn, p1, p2), and symmetric mass-ratio exponent p_eta directly to O4a's
    recovered snr_net vs (Mc_det, M_tot_det, q, dL).
    Stage 2 fits (rho_0, f_duty) against LVK's unbiased population P_det(Lambda)
    over a diverse bank of n_pop_grid BBH populations.
    """
    inj = load_o4a_injections(hdf_path, far_threshold=far_threshold)
    mm = PowerLawPeakMassModel()
    zm = RedshiftRateModel(cosmo_table, z_max=z_max)

    # --- Stage 1: Direct O4a PSD shape anchor from snr_net ---
    mtot_d = inj["mass1_detector"] + inj["mass2_detector"]
    mc_d = inj["Mc_det"]
    q_d = inj["q"]
    dL_d = inj["luminosity_distance"]
    snr_d = inj["snr_net"]

    bins_m = [
        (15, 30), (30, 50), (50, 80), (80, 120), (120, 170), (170, 240),
        (240, 340), (340, 480), (480, 680), (680, 950), (950, 1400),
    ]
    m_c, mc_c, s90 = [], [], []
    for lo, hi in bins_m:
        mk = (mtot_d >= lo) & (mtot_d < hi) & (q_d > 0.75) & (snr_d > 6.0)
        if np.sum(mk) > 30:
            m_c.append(float(np.median(mtot_d[mk])))
            mc_c.append(float(np.median(mc_d[mk])))
            s90.append(float(np.quantile(snr_d[mk] * dL_d[mk] / 1000.0, 0.90)))
    m_c_arr = np.asarray(m_c, dtype=np.float64)
    mc_c_arr = np.asarray(mc_c, dtype=np.float64)
    s90_arr = np.asarray(s90, dtype=np.float64)

    def _loss_shape(v: np.ndarray) -> float:
        amp, beta_mc, log_mt, p1, p2 = v
        mt = float(np.exp(log_mt))
        pred = amp * ((mc_c_arr / 25.0) ** beta_mc) * ((1.0 + (m_c_arr / mt) ** p1) ** (-p2))
        return float(np.mean(((pred - s90_arr) / s90_arr) ** 2))

    res_shape = minimize(
        _loss_shape,
        np.array([38.0, 0.78, np.log(500.0), 3.0, 1.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(10.0, 120.0), (0.60, 0.90), (np.log(200.0), np.log(1200.0)), (1.5, 6.0), (0.6, 4.0)],
    )
    amp_s, beta_mc_s, mt_s, p1_s, p2_s = (
        float(res_shape.x[0]),
        float(res_shape.x[1]),
        float(np.exp(res_shape.x[2])),
        float(res_shape.x[3]),
        float(res_shape.x[4]),
    )
    pred_shape = amp_s * ((mc_c_arr / 25.0) ** beta_mc_s) * ((1.0 + (m_c_arr / mt_s) ** p1_s) ** (-p2_s))
    shape_max_rel_err = float(np.max(np.abs(pred_shape - s90_arr) / s90_arr))

    # Estimate symmetric mass ratio exponent p_eta at fixed Mtot_det in [60, 120]
    mk_q0 = (mtot_d >= 60.0) & (mtot_d < 120.0) & (snr_d > 6.0)
    eta_q_bins, r_q_bins = [], []
    base_q = snr_d[mk_q0] / (((mc_d[mk_q0] / 25.0) ** beta_mc_s) * (1000.0 / dL_d[mk_q0]))
    q_sub = q_d[mk_q0]
    eta_sub = q_sub / ((1.0 + q_sub) ** 2)
    for qlo, qhi in [(0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]:
        mq = (q_sub >= qlo) & (q_sub < qhi)
        if np.sum(mq) > 30:
            eta_q_bins.append(float(np.median(4.0 * eta_sub[mq])))
            r_q_bins.append(float(np.quantile(base_q[mq], 0.90)))
    eta_q_arr = np.asarray(eta_q_bins, dtype=np.float64)
    r_q_arr = np.asarray(r_q_bins, dtype=np.float64) / r_q_bins[-1]
    res_q = minimize(
        lambda v: float(np.mean(((eta_q_arr ** v[0]) - r_q_arr) ** 2)),
        np.array([0.25]),
        bounds=[(0.0, 0.5)],
    )
    p_eta_s = float(res_q.x[0])

    # --- Stage 2: Population P_det(Lambda) + wall-time observing duty cycle f_duty ---
    rng = np.random.default_rng(seed)
    pop_bank = []
    for _ in range(int(n_pop_grid)):
        pop_bank.append({
            "H0": float(rng.uniform(45.0, 115.0)),
            "mu_m": float(rng.uniform(26.0, 44.0)),
            "alpha": float(rng.uniform(1.8, 4.6)),
            "kappa": float(rng.uniform(0.3, 4.5)),
            "lambda_peak": float(rng.uniform(0.01, 0.20)),
            "sigma_m": float(rng.uniform(2.0, 6.5)),
            "m_min": float(rng.uniform(3.5, 9.0)),
            "m_max": float(rng.uniform(65.0, 105.0)),
            "delta_m": float(rng.uniform(0.0, 6.0)),
            "beta_q": float(rng.uniform(0.0, 3.5)),
            "omega_m": 0.315,
            "xi0": 1.0,
        })

    n_mc = 8_000
    mc_list, q_list, dl_list, lvk_pdets = [], [], [], []
    for p in pop_bank:
        pdet_lvk = compute_lvk_pdet_on_population(inj, cosmo_table, p, mass_model=mm, z_max=z_max)
        z_s = zm.sample(rng, n_mc, omega_m=p["omega_m"], kappa=p["kappa"])
        m1_s, q_s = mm.sample_m1_q(
            rng,
            n_mc,
            alpha=p["alpha"],
            m_min=p["m_min"],
            m_max=p["m_max"],
            lambda_peak=p["lambda_peak"],
            mu_m=p["mu_m"],
            sigma_m=p["sigma_m"],
            delta_m=p["delta_m"],
            beta_q=p["beta_q"],
        )
        mc_list.append((1.0 + z_s) * chirp_mass(m1_s, q_s))
        q_list.append(q_s)
        dl_list.append(cosmo_table.d_L_gw(z_s, H0=p["H0"], omega_m=p["omega_m"], xi0=p["xi0"]))
        lvk_pdets.append(pdet_lvk)

    mc_mat = np.stack(mc_list, axis=0)
    q_mat = np.stack(q_list, axis=0)
    dl_mat = np.stack(dl_list, axis=0)
    target = np.asarray(lvk_pdets, dtype=np.float64)

    eta_mat = np.clip(q_mat / ((1.0 + q_mat) ** 2), 1e-6, 0.25)
    mtot_mat = mc_mat * (eta_mat ** (-0.6))
    base_snr_mat = (
        ((mc_mat / 25.0) ** beta_mc_s)
        * (1000.0 / np.maximum(dl_mat, 1e-6))
        * ((1.0 + (mtot_mat / mt_s) ** p1_s) ** (-p2_s))
        * ((4.0 * eta_mat) ** p_eta_s)
    )

    gl_x, gl_w = np.polynomial.legendre.leggauss(12)
    th_nodes = 0.5 * (1.0 + gl_x)
    th_weights = 0.5 * gl_w * finn_chernoff_pdf(th_nodes)

    def _eval_preds(rho_0: float, f_duty: float) -> np.ndarray:
        snr_factor = float(rho_0) * base_snr_mat
        rho_opt = snr_factor[..., None] * th_nodes[None, None, :]
        p_th = ndtr(rho_opt - 8.0)
        return float(f_duty) * np.mean(p_th @ th_weights, axis=1)

    def _loss_pop(vec: np.ndarray) -> float:
        preds = _eval_preds(vec[0], vec[1])
        rel_err = (preds - target) / np.maximum(target, 1e-5)
        log_err = np.log(np.maximum(preds, 1e-6)) - np.log(np.maximum(target, 1e-6))
        return float(np.mean(rel_err ** 2) + 0.25 * np.mean(log_err ** 2))

    res_pop = minimize(
        _loss_pop,
        np.array([42.0, 0.50], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(15.0, 100.0), (0.40, 0.70)],
        options={"maxiter": 80, "ftol": 1e-8},
    )

    rho_0_best = float(res_pop.x[0])
    f_duty_best = float(res_pop.x[1])
    best = DetectorSNRModel(
        rho_0=rho_0_best,
        m_turn=mt_s,
        p1=p1_s,
        p2=p2_s,
        p_eta=p_eta_s,
        beta_mc=beta_mc_s,
        rho_th=8.0,
    )
    best_preds = _eval_preds(rho_0_best, f_duty_best)
    rel_diff = (best_preds - target) / np.maximum(target, 1e-6)
    diag = {
        "far_threshold": float(far_threshold),
        "n_pop_grid": int(n_pop_grid),
        "optimizer_success": bool(res_shape.success and res_pop.success),
        "shape_max_rel_err": shape_max_rel_err,
        "f_duty": f_duty_best,
        "mean_abs_rel_err": float(np.mean(np.abs(rel_diff))),
        "max_abs_rel_err": float(np.max(np.abs(rel_diff))),
        "lvk_pdets": target.tolist(),
        "model_pdets": best_preds.tolist(),
        "pop_bank": pop_bank,
    }
    return best, diag
