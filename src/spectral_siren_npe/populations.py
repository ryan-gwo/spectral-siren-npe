"""Astrophysical BBH mass spectra, redshift merger-rate models, and priors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr, ndtri

from spectral_siren_npe.cosmology import CosmologyTable


def chirp_mass(m1: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Compute chirp mass Mc = m1 * q^(3/5) / (1 + q)^(1/5)."""
    m1_arr = np.asarray(m1, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    return m1_arr * (q_arr ** 0.6) / ((1.0 + q_arr) ** 0.2)


def m1_from_chirp_mass(Mc: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Invert chirp mass to primary mass m1 = Mc * (1 + q)^(1/5) / q^(3/5)."""
    mc_arr = np.asarray(Mc, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    return mc_arr * ((1.0 + q_arr) ** 0.2) / (q_arr ** 0.6)


def talbot_thrane_smoothing(
    m: ArrayLike, m_min: ArrayLike, delta_m: ArrayLike
) -> np.ndarray:
    """Talbot & Thrane (2018) low-mass smooth turn-on function S(m | m_min, delta_m)."""
    m_arr, m_min_arr, dm_arr = np.broadcast_arrays(
        np.asarray(m, dtype=np.float64),
        np.asarray(m_min, dtype=np.float64),
        np.asarray(delta_m, dtype=np.float64),
    )
    out = np.zeros_like(m_arr, dtype=np.float64)
    hard_mask = dm_arr <= 1e-9
    if np.any(hard_mask):
        out[hard_mask] = np.where(m_arr[hard_mask] >= m_min_arr[hard_mask], 1.0, 0.0)

    smooth_mask = ~hard_mask
    if np.any(smooth_mask):
        mp = m_arr[smooth_mask] - m_min_arr[smooth_mask]
        dm_s = dm_arr[smooth_mask]
        s_val = np.zeros_like(mp)
        above = mp >= dm_s
        mid = (mp > 0.0) & (mp < dm_s)
        s_val[above] = 1.0
        if np.any(mid):
            mp_m = mp[mid]
            dm_m = dm_s[mid]
            expo = np.clip(dm_m / mp_m + dm_m / (mp_m - dm_m), -700.0, 700.0)
            s_val[mid] = 1.0 / (1.0 + np.exp(expo))
        out[smooth_mask] = s_val
    return out


def truncated_powerlaw_pdf(
    m: ArrayLike, alpha: ArrayLike, m_min: ArrayLike, m_max: ArrayLike
) -> np.ndarray:
    """Normalized power-law p(m) proportional to m^(-alpha) on [m_min, m_max]."""
    m_arr, a_arr, lo_arr, hi_arr = np.broadcast_arrays(
        np.asarray(m, dtype=np.float64),
        np.asarray(alpha, dtype=np.float64),
        np.asarray(m_min, dtype=np.float64),
        np.asarray(m_max, dtype=np.float64),
    )
    in_bounds = (m_arr >= lo_arr) & (m_arr <= hi_arr) & (lo_arr > 0.0) & (hi_arr > lo_arr)
    out = np.zeros_like(m_arr, dtype=np.float64)
    if not np.any(in_bounds):
        return out

    mv = m_arr[in_bounds]
    av = a_arr[in_bounds]
    lov = lo_arr[in_bounds]
    hiv = hi_arr[in_bounds]

    gamma1 = 1.0 - av
    log_ratio = np.log(hiv / lov)
    x = gamma1 * log_ratio
    small = np.abs(x) < 1e-6
    factor = np.empty_like(x)
    factor[~small] = np.expm1(x[~small]) / x[~small]
    xs = x[small]
    factor[small] = 1.0 + 0.5 * xs + (xs ** 2) / 6.0 + (xs ** 3) / 24.0
    norm = (lov ** gamma1) * log_ratio * factor
    # Evaluate (mv / lov)^(-av) / (lov * log_ratio * factor) to prevent underflow
    out[in_bounds] = ((mv / lov) ** (-av)) / (lov * log_ratio * factor)
    return out


def truncated_normal_pdf(
    m: ArrayLike,
    mu: ArrayLike,
    sigma: ArrayLike,
    m_min: ArrayLike,
    m_max: ArrayLike,
) -> np.ndarray:
    """Normalized Gaussian truncated to [m_min, m_max]."""
    m_arr, mu_arr, sig_arr, lo_arr, hi_arr = np.broadcast_arrays(
        np.asarray(m, dtype=np.float64),
        np.asarray(mu, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(m_min, dtype=np.float64),
        np.asarray(m_max, dtype=np.float64),
    )
    in_bounds = (
        (m_arr >= lo_arr) & (m_arr <= hi_arr) & (sig_arr > 0.0) & (hi_arr > lo_arr)
    )
    out = np.zeros_like(m_arr, dtype=np.float64)
    if not np.any(in_bounds):
        return out

    mv = m_arr[in_bounds]
    muv = mu_arr[in_bounds]
    sv = sig_arr[in_bounds]
    lov = lo_arr[in_bounds]
    hiv = hi_arr[in_bounds]

    cdf_hi = ndtr((hiv - muv) / sv)
    cdf_lo = ndtr((lov - muv) / sv)
    z_norm = np.maximum(cdf_hi - cdf_lo, 1e-300)
    gauss = np.exp(-0.5 * (((mv - muv) / sv) ** 2)) / (np.sqrt(2.0 * np.pi) * sv)
    out[in_bounds] = gauss / z_norm
    return out


def conditional_q_pdf(
    q: ArrayLike, m1_src: ArrayLike, m_min: ArrayLike, beta_q: ArrayLike
) -> np.ndarray:
    """Normalized conditional mass-ratio PDF p(q | m1_src, beta_q) on [m_min/m1_src, 1]."""
    q_arr, m1_arr, lo_arr, b_arr = np.broadcast_arrays(
        np.asarray(q, dtype=np.float64),
        np.asarray(m1_src, dtype=np.float64),
        np.asarray(m_min, dtype=np.float64),
        np.asarray(beta_q, dtype=np.float64),
    )
    q_min = np.clip(lo_arr / np.maximum(m1_arr, 1e-12), 0.0, 1.0 - 1e-12)
    in_bounds = (q_arr >= q_min) & (q_arr <= 1.0) & (m1_arr >= lo_arr)
    out = np.zeros_like(q_arr, dtype=np.float64)
    if not np.any(in_bounds):
        return out

    qv = q_arr[in_bounds]
    qmv = q_min[in_bounds]
    bv = b_arr[in_bounds]
    b1 = 1.0 + bv
    lq = -np.log(qmv)
    x = b1 * lq
    small = np.abs(x) < 1e-6
    factor = np.empty_like(x)
    # (1 - exp(-x)) / x = -expm1(-x) / x
    # Wait: for large positive x, -expm1(-x)/x -> 1/x; for large negative x, -expm1(-x)/x -> exp(|x|)/|x|.
    pos = (~small) & (x >= 0.0)
    neg = (~small) & (x < 0.0)
    if np.any(pos):
        factor[pos] = -np.expm1(-x[pos]) / x[pos]
    if np.any(neg):
        # q^b / norm -> avoid overflow when x < 0 by factoring qmv^(b1):
        # We compute pdf directly via qmv^(-b1) below; keep norm = lq * (-expm1(-x)/x) for moderate x
        factor[neg] = -np.expm1(-np.clip(x[neg], -500.0, 0.0)) / x[neg]
    xs = x[small]
    factor[small] = 1.0 - 0.5 * xs + (xs ** 2) / 6.0 - (xs ** 3) / 24.0
    norm = lq * factor
    out[in_bounds] = (qv ** bv) / norm
    return out


def sample_conditional_q(
    rng: np.random.Generator,
    m1_src: np.ndarray,
    m_min: float | np.ndarray,
    beta_q: float,
) -> np.ndarray:
    """Exact analytical inverse-CDF sampling of q | (m1_src, m_min, beta_q)."""
    m1_arr = np.asarray(m1_src, dtype=np.float64)
    m_min_arr = np.asarray(m_min, dtype=np.float64)
    q_min = np.clip(m_min_arr / np.maximum(m1_arr, 1e-12), 1e-12, 1.0 - 1e-12)
    u = rng.uniform(0.0, 1.0, size=m1_arr.shape)
    b1 = 1.0 + float(beta_q)
    lq = -np.log(q_min)
    x = b1 * lq

    log_q = np.empty_like(m1_arr, dtype=np.float64)
    small = np.abs(x) < 1e-6
    pos = (~small) & (b1 > 0.0)
    neg = (~small) & (b1 < 0.0)

    if np.any(small):
        log_q[small] = (u[small] - 1.0) * lq[small]
    if np.any(pos):
        log_q[pos] = np.log1p((1.0 - u[pos]) * np.expm1(-x[pos])) / b1
    if np.any(neg):
        log_q[neg] = -lq[neg] + np.log1p(u[neg] * np.expm1(x[neg])) / b1

    return np.clip(np.exp(log_q), q_min, 1.0)


def _piecewise_gl_integral_1d(
    fn, breakpoints: Sequence[float], gl_order: int = 64
) -> float:
    """Evaluate 1D integral with Gauss-Legendre quadrature split at sorted breakpoints."""
    pts = sorted(float(p) for p in breakpoints)
    gl_x, gl_w = np.polynomial.legendre.leggauss(int(gl_order))
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 1e-12:
            continue
        mid = 0.5 * (a + b)
        hw = 0.5 * (b - a)
        nodes = mid + hw * gl_x
        vals = fn(nodes)
        total += float(np.sum(vals * gl_w) * hw)
    return total


class PowerLawPeakMassModel:
    """Truncated and independently normalized Power-Law + Peak mass distribution.

    Supports optional low-mass smoothing (delta_m), redshift evolution of mu_m(z),
    and optional co-evolving cutoffs for Exp 5 systematics testing.
    """

    def __init__(
        self,
        evolution_mode: str = "none",
        coevolve_cutoffs: str = "none",
        gl_order: int = 64,
    ) -> None:
        if evolution_mode not in {"none", "linear", "bounded"}:
            raise ValueError(f"Unsupported evolution_mode: {evolution_mode}")
        if coevolve_cutoffs not in {"none", "additive", "multiplicative"}:
            raise ValueError(f"Unsupported coevolve_cutoffs: {coevolve_cutoffs}")
        self.evolution_mode = evolution_mode
        self.coevolve_cutoffs = coevolve_cutoffs
        self.gl_order = int(gl_order)
        self._gl_x, self._gl_w = np.polynomial.legendre.leggauss(self.gl_order)

    def effective_params_at_z(
        self,
        z: ArrayLike,
        mu_m0: float,
        m_min0: float,
        m_max0: float,
        gamma_z: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (mu_m(z), m_min(z), m_max(z)) at redshift(s) z."""
        z_arr = np.asarray(z, dtype=np.float64)
        if self.evolution_mode == "none" or abs(gamma_z) == 0.0:
            mu_z = np.full_like(z_arr, float(mu_m0), dtype=np.float64)
        elif self.evolution_mode == "linear":
            mu_z = float(mu_m0) + float(gamma_z) * z_arr
        else:  # bounded
            mu_z = float(mu_m0) + float(gamma_z) * (z_arr / (1.0 + z_arr))

        if self.coevolve_cutoffs == "none":
            lo_z = np.full_like(z_arr, float(m_min0), dtype=np.float64)
            hi_z = np.full_like(z_arr, float(m_max0), dtype=np.float64)
        elif self.coevolve_cutoffs == "additive":
            shift = mu_z - float(mu_m0)
            lo_z = np.maximum(0.5, float(m_min0) + shift)
            hi_z = np.maximum(lo_z + 1.0, float(m_max0) + shift)
        else:  # multiplicative
            scale = np.maximum(0.1, mu_z / float(mu_m0))
            lo_z = np.maximum(0.5, float(m_min0) * scale)
            hi_z = np.maximum(lo_z + 1.0, float(m_max0) * scale)
        return mu_z, lo_z, hi_z

    def _unnorm_m1(
        self,
        m1: np.ndarray,
        alpha: float,
        m_min: ArrayLike,
        m_max: ArrayLike,
        lambda_peak: float,
        mu_m: ArrayLike,
        sigma_m: float,
        delta_m: float,
    ) -> np.ndarray:
        pl = truncated_powerlaw_pdf(m1, alpha, m_min, m_max)
        if lambda_peak <= 0.0:
            mix = pl
        elif lambda_peak >= 1.0:
            mix = truncated_normal_pdf(m1, mu_m, sigma_m, m_min, m_max)
        else:
            pk = truncated_normal_pdf(m1, mu_m, sigma_m, m_min, m_max)
            mix = (1.0 - lambda_peak) * pl + lambda_peak * pk
        if delta_m <= 1e-9:
            return mix
        return mix * talbot_thrane_smoothing(m1, m_min, delta_m)

    def _norm_const_scalar(
        self,
        alpha: float,
        m_min: float,
        m_max: float,
        lambda_peak: float,
        mu_m: float,
        sigma_m: float,
        delta_m: float,
    ) -> float:
        if delta_m <= 1e-9:
            return 1.0
        bps = [m_min, min(m_min + delta_m, m_max), m_max]
        return _piecewise_gl_integral_1d(
            lambda m: self._unnorm_m1(
                m, alpha, m_min, m_max, lambda_peak, mu_m, sigma_m, delta_m
            ),
            bps,
            gl_order=self.gl_order,
        )

    def _norm_const_vec(
        self,
        alpha: float,
        m_min_arr: np.ndarray,
        m_max_arr: np.ndarray,
        lambda_peak: float,
        mu_m_arr: np.ndarray,
        sigma_m: float,
        delta_m: float,
    ) -> np.ndarray:
        """Vectorized piecewise GL normalization for 1D arrays of (mu_m, m_min, m_max)."""
        if delta_m <= 1e-9:
            return np.ones_like(mu_m_arr, dtype=np.float64)

        b_mid = np.minimum(m_min_arr + delta_m, m_max_arr)
        z_total = np.zeros_like(mu_m_arr, dtype=np.float64)
        for seg_lo, seg_hi in [(m_min_arr, b_mid), (b_mid, m_max_arr)]:
            active = (seg_hi - seg_lo) > 1e-12
            if not np.any(active):
                continue
            lo = seg_lo[active][:, None]
            hi = seg_hi[active][:, None]
            hw = 0.5 * (hi - lo)
            mid = 0.5 * (hi + lo)
            nodes = mid + hw * self._gl_x[None, :]  # (K, gl_order)
            vals = self._unnorm_m1(
                nodes,
                alpha,
                m_min_arr[active][:, None],
                m_max_arr[active][:, None],
                lambda_peak,
                mu_m_arr[active][:, None],
                sigma_m,
                delta_m,
            )
            z_total[active] += np.sum(vals * self._gl_w[None, :], axis=1) * hw[:, 0]
        return np.maximum(z_total, 1e-300)

    def pdf_m1(
        self,
        m1_src: ArrayLike,
        alpha: float,
        m_min: float,
        m_max: float,
        lambda_peak: float,
        mu_m: float,
        sigma_m: float,
        delta_m: float = 0.0,
        z: ArrayLike | None = None,
        gamma_z: float = 0.0,
    ) -> np.ndarray:
        """Evaluate normalized primary mass PDF p(m1_src | Lambda_m, z)."""
        m1_arr = np.asarray(m1_src, dtype=np.float64)
        if z is None or self.evolution_mode == "none" or abs(gamma_z) == 0.0:
            z_m = self._norm_const_scalar(
                alpha, m_min, m_max, lambda_peak, mu_m, sigma_m, delta_m
            )
            return (
                self._unnorm_m1(
                    m1_arr, alpha, m_min, m_max, lambda_peak, mu_m, sigma_m, delta_m
                )
                / z_m
            )

        m1_b, z_b = np.broadcast_arrays(m1_arr, np.asarray(z, dtype=np.float64))
        orig_shape = m1_b.shape
        m1_flat = m1_b.ravel()
        z_flat = z_b.ravel()
        mu_z, lo_z, hi_z = self.effective_params_at_z(z_flat, mu_m, m_min, m_max, gamma_z)
        z_m = self._norm_const_vec(
            alpha, lo_z, hi_z, lambda_peak, mu_z, sigma_m, delta_m
        )
        unnorm = self._unnorm_m1(
            m1_flat, alpha, lo_z, hi_z, lambda_peak, mu_z, sigma_m, delta_m
        )
        return (unnorm / z_m).reshape(orig_shape)

    def pdf_m1_q(
        self,
        m1_src: ArrayLike,
        q: ArrayLike,
        alpha: float,
        m_min: float,
        m_max: float,
        lambda_peak: float,
        mu_m: float,
        sigma_m: float,
        delta_m: float = 0.0,
        beta_q: float = 1.1,
        z: ArrayLike | None = None,
        gamma_z: float = 0.0,
    ) -> np.ndarray:
        """Evaluate joint p(m1_src, q | Lambda_m, z) = p(m1_src) * p(q | m1_src)."""
        p_m1 = self.pdf_m1(
            m1_src,
            alpha,
            m_min,
            m_max,
            lambda_peak,
            mu_m,
            sigma_m,
            delta_m=delta_m,
            z=z,
            gamma_z=gamma_z,
        )
        if z is None or self.coevolve_cutoffs == "none" or abs(gamma_z) == 0.0:
            lo_eff = m_min
        else:
            _, lo_eff, _ = self.effective_params_at_z(z, mu_m, m_min, m_max, gamma_z)
        p_q = conditional_q_pdf(q, m1_src, lo_eff, beta_q)
        return p_m1 * p_q

    def sample_m1_q(
        self,
        rng: np.random.Generator,
        size: int,
        alpha: float,
        m_min: float,
        m_max: float,
        lambda_peak: float,
        mu_m: float,
        sigma_m: float,
        delta_m: float = 0.0,
        beta_q: float = 1.1,
        z: np.ndarray | None = None,
        gamma_z: float = 0.0,
        n_grid: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse-CDF sample (m1_src, q) of shape (size,)."""
        if z is None or self.evolution_mode == "none" or abs(gamma_z) == 0.0:
            grid = np.linspace(m_min, m_max, int(n_grid), dtype=np.float64)
            # Midpoint rule / GL-4 on each cell for high-accuracy CDF
            gl_x, gl_w = np.polynomial.legendre.leggauss(4)
            left = grid[:-1, None]
            right = grid[1:, None]
            hw = 0.5 * (right - left)
            nodes = 0.5 * (left + right) + hw * gl_x[None, :]
            vals = self._unnorm_m1(
                nodes, alpha, m_min, m_max, lambda_peak, mu_m, sigma_m, delta_m
            )
            cell_int = np.sum(vals * gl_w[None, :], axis=1) * hw[:, 0]
            cdf = np.zeros(grid.size, dtype=np.float64)
            cdf[1:] = np.cumsum(cell_int)
            cdf /= cdf[-1]

            u = rng.uniform(0.0, 1.0, size=int(size))
            m1 = np.interp(u, cdf, grid)
            q = sample_conditional_q(rng, m1, m_min, beta_q)
            return m1, q

        # Redshift-dependent mass spectrum: vectorized per-event CDF evaluation
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape != (int(size),):
            raise ValueError(f"z shape {z_arr.shape} must match size ({size},)")
        mu_z, lo_z, hi_z = self.effective_params_at_z(z_arr, mu_m, m_min, m_max, gamma_z)
        if delta_m <= 1e-9:
            # The unsmoothed mixture admits direct inverse sampling at every redshift.
            u = rng.uniform(size=size)
            use_peak = u < lambda_peak
            m1 = np.empty(size, dtype=np.float64)
            if np.any(use_peak):
                lower = ndtr((lo_z[use_peak] - mu_z[use_peak]) / sigma_m)
                upper = ndtr((hi_z[use_peak] - mu_z[use_peak]) / sigma_m)
                p = lower + (u[use_peak] / lambda_peak) * (upper - lower)
                m1[use_peak] = mu_z[use_peak] + sigma_m * ndtri(np.clip(p, 1e-15, 1 - 1e-15))
            power = ~use_peak
            if np.any(power):
                fraction = (u[power] - lambda_peak) / (1 - lambda_peak)
                lo, hi = lo_z[power], hi_z[power]
                exponent = 1 - alpha
                if abs(exponent) < 1e-9:
                    m1[power] = lo * (hi / lo) ** fraction
                else:
                    m1[power] = (lo ** exponent + fraction * (hi ** exponent - lo ** exponent)) ** (1 / exponent)
            return m1, sample_conditional_q(rng, m1, lo_z, beta_q)

        t = np.linspace(0.0, 1.0, int(n_grid), dtype=np.float64)
        m_grid = lo_z[:, None] + (hi_z - lo_z)[:, None] * t[None, :]  # (size, n_grid)
        # Trapezoidal integration on dense 512-point grid
        vals = self._unnorm_m1(
            m_grid,
            alpha,
            lo_z[:, None],
            hi_z[:, None],
            lambda_peak,
            mu_z[:, None],
            sigma_m,
            delta_m,
        )
        dm = (hi_z - lo_z) / (n_grid - 1)
        trap = 0.5 * (vals[:, :-1] + vals[:, 1:]) * dm[:, None]
        cdf = np.zeros_like(m_grid)
        cdf[:, 1:] = np.cumsum(trap, axis=1)
        cdf /= np.maximum(cdf[:, -1:], 1e-300)

        u = rng.uniform(0.0, 1.0, size=int(size))
        # Row-wise inverse interpolation
        m1 = np.empty(int(size), dtype=np.float64)
        for i in range(int(size)):
            m1[i] = np.interp(u[i], cdf[i], m_grid[i])
        q = sample_conditional_q(rng, m1, lo_z, beta_q)
        return m1, q


class PurePowerLawMassModel(PowerLawPeakMassModel):
    """Truncated pure power-law mass model (lambda_peak = 0)."""

    def pdf_m1(
        self,
        m1_src: ArrayLike,
        alpha: float,
        m_min: float,
        m_max: float,
        delta_m: float = 0.0,
        **kwargs,
    ) -> np.ndarray:
        return super().pdf_m1(
            m1_src,
            alpha=alpha,
            m_min=m_min,
            m_max=m_max,
            lambda_peak=0.0,
            mu_m=35.0,
            sigma_m=3.5,
            delta_m=delta_m,
        )

    def pdf_m1_q(
        self,
        m1_src: ArrayLike,
        q: ArrayLike,
        alpha: float,
        m_min: float,
        m_max: float,
        delta_m: float = 0.0,
        beta_q: float = 1.1,
        **kwargs,
    ) -> np.ndarray:
        return super().pdf_m1_q(
            m1_src,
            q,
            alpha=alpha,
            m_min=m_min,
            m_max=m_max,
            lambda_peak=0.0,
            mu_m=35.0,
            sigma_m=3.5,
            delta_m=delta_m,
            beta_q=beta_q,
        )

    def sample_m1_q(
        self,
        rng: np.random.Generator,
        size: int,
        alpha: float,
        m_min: float,
        m_max: float,
        delta_m: float = 0.0,
        beta_q: float = 1.1,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return super().sample_m1_q(
            rng,
            size,
            alpha=alpha,
            m_min=m_min,
            m_max=m_max,
            lambda_peak=0.0,
            mu_m=35.0,
            sigma_m=3.5,
            delta_m=delta_m,
            beta_q=beta_q,
        )


class BrokenPowerLawTwoPeaksMassModel:
    """Broken Power-Law + 2 Gaussian Peaks mass distribution (Stage D / GWTC-4.0)."""

    def __init__(self, gl_order: int = 64) -> None:
        self.gl_order = int(gl_order)

    @staticmethod
    def _broken_powerlaw_pdf(
        m: np.ndarray,
        alpha1: float,
        alpha2: float,
        m_min: float,
        m_max: float,
        m_break: float,
    ) -> np.ndarray:
        mb = float(np.clip(m_break, m_min + 1e-6, m_max - 1e-6))
        out = np.zeros_like(m, dtype=np.float64)
        in_b = (m >= m_min) & (m <= m_max)
        if not np.any(in_b):
            return out

        def _pl_int(a: float, lo: float, hi: float) -> float:
            g = 1.0 - a
            lr = np.log(hi / lo)
            x = g * lr
            if abs(x) < 1e-6:
                fac = 1.0 + 0.5 * x + (x ** 2) / 6.0 + (x ** 3) / 24.0
            else:
                fac = np.expm1(x) / x
            return float(((lo / mb) ** (1.0 - a)) * mb * lr * fac)

        norm = _pl_int(alpha1, m_min, mb) + _pl_int(alpha2, mb, m_max)
        mv = m[in_b]
        unnorm = np.where(
            mv <= mb, (mv / mb) ** (-alpha1), (mv / mb) ** (-alpha2)
        )
        out[in_b] = unnorm / norm
        return out

    def _unnorm_m1(
        self,
        m1: np.ndarray,
        alpha1: float,
        alpha2: float,
        m_break: float,
        m_min: float,
        m_max: float,
        lambda1: float,
        mu1: float,
        sigma1: float,
        lambda2: float,
        mu2: float,
        sigma2: float,
        delta_m: float,
    ) -> np.ndarray:
        w_pl = max(0.0, 1.0 - lambda1 - lambda2)
        bpl = self._broken_powerlaw_pdf(m1, alpha1, alpha2, m_min, m_max, m_break)
        pk1 = truncated_normal_pdf(m1, mu1, sigma1, m_min, m_max)
        pk2 = truncated_normal_pdf(m1, mu2, sigma2, m_min, m_max)
        mix = w_pl * bpl + lambda1 * pk1 + lambda2 * pk2
        if delta_m <= 1e-9:
            return mix
        return mix * talbot_thrane_smoothing(m1, m_min, delta_m)

    def pdf_m1(
        self,
        m1_src: ArrayLike,
        alpha1: float,
        alpha2: float,
        m_break: float,
        m_min: float,
        m_max: float,
        lambda1: float,
        mu1: float,
        sigma1: float,
        lambda2: float,
        mu2: float,
        sigma2: float,
        delta_m: float = 0.0,
    ) -> np.ndarray:
        m1_arr = np.asarray(m1_src, dtype=np.float64)
        bps = {float(m_min), float(m_max), float(np.clip(m_break, m_min, m_max))}
        if delta_m > 1e-9:
            bps.add(float(min(m_min + delta_m, m_max)))
        z_m = _piecewise_gl_integral_1d(
            lambda m: self._unnorm_m1(
                m,
                alpha1,
                alpha2,
                m_break,
                m_min,
                m_max,
                lambda1,
                mu1,
                sigma1,
                lambda2,
                mu2,
                sigma2,
                delta_m,
            ),
            sorted(bps),
            gl_order=self.gl_order,
        )
        return (
            self._unnorm_m1(
                m1_arr,
                alpha1,
                alpha2,
                m_break,
                m_min,
                m_max,
                lambda1,
                mu1,
                sigma1,
                lambda2,
                mu2,
                sigma2,
                delta_m,
            )
            / z_m
        )

    def pdf_m1_q(
        self,
        m1_src: ArrayLike,
        q: ArrayLike,
        alpha1: float,
        alpha2: float,
        m_break: float,
        m_min: float,
        m_max: float,
        lambda1: float,
        mu1: float,
        sigma1: float,
        lambda2: float,
        mu2: float,
        sigma2: float,
        delta_m: float = 0.0,
        beta_q: float = 1.1,
    ) -> np.ndarray:
        p_m1 = self.pdf_m1(
            m1_src,
            alpha1,
            alpha2,
            m_break,
            m_min,
            m_max,
            lambda1,
            mu1,
            sigma1,
            lambda2,
            mu2,
            sigma2,
            delta_m=delta_m,
        )
        p_q = conditional_q_pdf(q, m1_src, m_min, beta_q)
        return p_m1 * p_q

    def sample_m1_q(
        self,
        rng: np.random.Generator,
        size: int,
        alpha1: float,
        alpha2: float,
        m_break: float,
        m_min: float,
        m_max: float,
        lambda1: float,
        mu1: float,
        sigma1: float,
        lambda2: float,
        mu2: float,
        sigma2: float,
        delta_m: float = 0.0,
        beta_q: float = 1.1,
        n_grid: int = 640,
    ) -> Tuple[np.ndarray, np.ndarray]:
        grid = np.linspace(m_min, m_max, int(n_grid), dtype=np.float64)
        gl_x, gl_w = np.polynomial.legendre.leggauss(4)
        left = grid[:-1, None]
        right = grid[1:, None]
        hw = 0.5 * (right - left)
        nodes = 0.5 * (left + right) + hw * gl_x[None, :]
        vals = self._unnorm_m1(
            nodes,
            alpha1,
            alpha2,
            m_break,
            m_min,
            m_max,
            lambda1,
            mu1,
            sigma1,
            lambda2,
            mu2,
            sigma2,
            delta_m,
        )
        cell_int = np.sum(vals * gl_w[None, :], axis=1) * hw[:, 0]
        cdf = np.zeros(grid.size, dtype=np.float64)
        cdf[1:] = np.cumsum(cell_int)
        cdf /= cdf[-1]

        u = rng.uniform(0.0, 1.0, size=int(size))
        m1 = np.interp(u, cdf, grid)
        q = sample_conditional_q(rng, m1, m_min, beta_q)
        return m1, q


class PairingMassModel:
    """Common-BH pairing mass model from Magana Hernandez & Palmese (2025) Eqs. (5)-(6).

    p(m1, m2 | Lambda_m) proportional to p_BH(m1) * p_BH(m2) * (m2 / m1)^beta
    for m_min <= m2 <= m1 <= m_max.
    """

    def __init__(self, base_model, gl_order: int = 48) -> None:
        self.base_model = base_model
        self.gl_order = int(gl_order)
        self._gl_x, self._gl_w = np.polynomial.legendre.leggauss(self.gl_order)

    def _normalization(self, m_min: float, m_max: float, beta_q: float, **kwargs) -> float:
        # Integrate over m1 in [m_min, m_max], q in [m_min / m1, 1] with dm2 = m1 dq.
        hw1 = 0.5 * (m_max - m_min)
        mid1 = 0.5 * (m_max + m_min)
        m1_nodes = mid1 + hw1 * self._gl_x  # (G,)
        p_m1 = self.base_model.pdf_m1(m1_nodes, m_min=m_min, m_max=m_max, **kwargs)

        q_lo = m_min / m1_nodes[:, None]
        q_hi = 1.0
        hw_q = 0.5 * (q_hi - q_lo)
        mid_q = 0.5 * (q_hi + q_lo)
        q_nodes = mid_q + hw_q * self._gl_x[None, :]  # (G, G)
        m2_nodes = m1_nodes[:, None] * q_nodes
        p_m2 = self.base_model.pdf_m1(m2_nodes, m_min=m_min, m_max=m_max, **kwargs)

        integrand = p_m1[:, None] * p_m2 * (q_nodes ** beta_q) * m1_nodes[:, None]
        inner = np.sum(integrand * self._gl_w[None, :], axis=1) * hw_q[:, 0]
        return float(np.sum(inner * self._gl_w) * hw1)

    def pdf_m1_m2(
        self,
        m1_src: ArrayLike,
        m2_src: ArrayLike,
        m_min: float,
        m_max: float,
        beta_q: float = 1.1,
        **kwargs,
    ) -> np.ndarray:
        m1_arr, m2_arr = np.broadcast_arrays(
            np.asarray(m1_src, dtype=np.float64), np.asarray(m2_src, dtype=np.float64)
        )
        valid = (m1_arr >= m_min) & (m1_arr <= m_max) & (m2_arr >= m_min) & (m2_arr <= m1_arr)
        out = np.zeros_like(m1_arr, dtype=np.float64)
        if not np.any(valid):
            return out
        z_norm = self._normalization(m_min, m_max, beta_q, **kwargs)
        p1 = self.base_model.pdf_m1(m1_arr[valid], m_min=m_min, m_max=m_max, **kwargs)
        p2 = self.base_model.pdf_m1(m2_arr[valid], m_min=m_min, m_max=m_max, **kwargs)
        q_v = m2_arr[valid] / m1_arr[valid]
        out[valid] = p1 * p2 * (q_v ** beta_q) / z_norm
        return out

    def pdf_m1_q(
        self,
        m1_src: ArrayLike,
        q: ArrayLike,
        m_min: float,
        m_max: float,
        beta_q: float = 1.1,
        **kwargs,
    ) -> np.ndarray:
        m1_arr, q_arr = np.broadcast_arrays(
            np.asarray(m1_src, dtype=np.float64), np.asarray(q, dtype=np.float64)
        )
        return m1_arr * self.pdf_m1_m2(
            m1_arr, m1_arr * q_arr, m_min=m_min, m_max=m_max, beta_q=beta_q, **kwargs
        )


class RedshiftRateModel:
    """Detector-frame merger rate redshift distribution on finite [0, z_max]."""

    def __init__(
        self,
        cosmo_table: CosmologyTable,
        z_max: float = 3.0,
        n_cdf_bins: int = 512,
        gl_norm_order: int = 96,
    ) -> None:
        self.cosmo = cosmo_table
        self.z_max = float(z_max)
        self.n_cdf_bins = int(n_cdf_bins)
        self._gl_x, self._gl_w = np.polynomial.legendre.leggauss(int(gl_norm_order))
        self._z_edges = np.linspace(0.0, self.z_max, self.n_cdf_bins + 1, dtype=np.float64)
        gl4_x, gl4_w = np.polynomial.legendre.leggauss(4)
        left = self._z_edges[:-1, None]
        right = self._z_edges[1:, None]
        self._bin_hw = 0.5 * (right - left)
        self._bin_nodes = 0.5 * (left + right) + self._bin_hw * gl4_x[None, :]
        self._gl4_w = gl4_w

    def _unnorm_pdf(self, z: ArrayLike, omega_m: float, kappa: float) -> np.ndarray:
        z_arr = np.asarray(z, dtype=np.float64)
        in_b = (z_arr >= 0.0) & (z_arr <= self.z_max)
        out = np.zeros_like(z_arr, dtype=np.float64)
        if np.any(in_b):
            zv = z_arr[in_b]
            dvc = self.cosmo.dVc_dz_tilde(zv, omega_m)
            out[in_b] = dvc * ((1.0 + zv) ** (float(kappa) - 1.0))
        return out

    def normalization(self, omega_m: float, kappa: float) -> float:
        hw = 0.5 * self.z_max
        nodes = hw + hw * self._gl_x
        vals = self._unnorm_pdf(nodes, omega_m, kappa)
        return float(np.sum(vals * self._gl_w) * hw)

    def pdf(self, z: ArrayLike, omega_m: float, kappa: float) -> np.ndarray:
        z_norm = self.normalization(omega_m, kappa)
        return self._unnorm_pdf(z, omega_m, kappa) / z_norm

    def sample(
        self,
        rng: np.random.Generator,
        size: int,
        omega_m: float,
        kappa: float,
    ) -> np.ndarray:
        """Fast high-accuracy inverse-CDF sampling immune to high-kappa tail divergence."""
        vals = self._unnorm_pdf(self._bin_nodes, omega_m, kappa)
        cell_int = np.sum(vals * self._gl4_w[None, :], axis=1) * self._bin_hw[:, 0]
        cdf = np.zeros(self._z_edges.size, dtype=np.float64)
        cdf[1:] = np.cumsum(cell_int)
        cdf /= cdf[-1]

        u = rng.uniform(0.0, 1.0, size=int(size))
        return np.interp(u, cdf, self._z_edges)


@dataclass(frozen=True)
class PriorSpec:
    """Box prior + fixed hyperparameter specification for a given stage."""

    name: str
    free_names: Tuple[str, ...]
    low: np.ndarray
    high: np.ndarray
    fixed_params: Dict[str, float]
    mass_model: str = "pl_peak"

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=(int(size), len(self.free_names)))

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        in_b = np.all((arr >= self.low) & (arr <= self.high), axis=-1)
        log_vol = -float(np.sum(np.log(self.high - self.low)))
        return np.where(in_b, log_vol, -np.inf)

    def to_param_dict(self, theta: Sequence[float]) -> Dict[str, float]:
        out = dict(self.fixed_params)
        for name, val in zip(self.free_names, theta):
            out[name] = float(val)
        return out


_BASE_FIXED = {
    "H0": 70.0,
    "mu_m": 35.0,
    "alpha": 3.4,
    "kappa": 2.7,
    "lambda_peak": 0.04,
    "sigma_m": 3.5,
    "m_min": 5.0,
    "m_max": 85.0,
    "delta_m": 0.0,
    "beta_q": 1.1,
    "gamma_z": 0.0,
    "omega_m": 0.315,
    "xi0": 1.0,
}


def make_prior(
    name: str,
    bounds: Mapping[str, Tuple[float, float]],
    overrides: Mapping[str, float] | None = None,
    mass_model: str = "pl_peak",
) -> PriorSpec:
    fixed = dict(_BASE_FIXED)
    if overrides:
        fixed.update(overrides)
    free_names = tuple(bounds.keys())
    for k in free_names:
        fixed.pop(k, None)
    low = np.array([bounds[k][0] for k in free_names], dtype=np.float64)
    high = np.array([bounds[k][1] for k in free_names], dtype=np.float64)
    return PriorSpec(
        name=name,
        free_names=free_names,
        low=low,
        high=high,
        fixed_params=fixed,
        mass_model=mass_model,
    )


STAGE_PRIORS: Dict[str, PriorSpec] = {
    "stage_a": make_prior(
        "stage_a",
        {"H0": (40.0, 120.0), "mu_m": (25.0, 45.0)},
    ),
    "stage_b": make_prior(
        "stage_b",
        {
            "H0": (40.0, 120.0),
            "mu_m": (25.0, 45.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
        },
    ),
    "stage_b_mmax": make_prior(
        "stage_b_mmax",
        {
            "H0": (40.0, 120.0),
            "mu_m": (25.0, 45.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
            "m_max": (60.0, 110.0),
        },
    ),
    "stage_b_cutoffs": make_prior(
        "stage_b_cutoffs",
        {
            "H0": (40.0, 120.0),
            "mu_m": (25.0, 45.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
            "m_min": (3.0, 10.0),
            "m_max": (60.0, 110.0),
        },
    ),
    "stage_b_prime": make_prior(
        "stage_b_prime",
        {
            "H0": (40.0, 120.0),
            "mu_m": (25.0, 45.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
            "m_min": (3.0, 10.0),
            "m_max": (60.0, 110.0),
            "delta_m": (0.0, 8.0),
        },
    ),
    "pure_pl_fixed": make_prior(
        "pure_pl_fixed",
        {
            "H0": (40.0, 120.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
        },
        mass_model="pure_pl",
    ),
    "pure_pl_free": make_prior(
        "pure_pl_free",
        {
            "H0": (40.0, 120.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
            "m_min": (3.0, 10.0),
            "m_max": (60.0, 110.0),
        },
        mass_model="pure_pl",
    ),
    "stage_c": make_prior(
        "stage_c",
        {
            "H0": (40.0, 120.0),
            "mu_m": (25.0, 45.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
            "lambda_peak": (0.01, 0.25),
            "sigma_m": (1.5, 8.0),
            "m_min": (3.0, 10.0),
            "m_max": (60.0, 110.0),
            "delta_m": (0.0, 8.0),
            "beta_q": (-1.0, 4.0),
        },
    ),
    "exp7_modified_gw": make_prior(
        "exp7_modified_gw",
        {
            "H0": (40.0, 120.0),
            "mu_m": (25.0, 45.0),
            "alpha": (1.5, 5.0),
            "kappa": (0.0, 5.0),
            "lambda_peak": (0.01, 0.25),
            "sigma_m": (1.5, 8.0),
            "m_min": (3.0, 10.0),
            "m_max": (60.0, 110.0),
            "delta_m": (0.0, 8.0),
            "beta_q": (-1.0, 4.0),
            "omega_m": (0.15, 0.50),
            "xi0": (0.3, 3.0),
        },
    ),
    "stage_d_bpl2p_wide": make_prior(
        "stage_d_bpl2p_wide",
        {
            "H0": (20.0, 220.0),
            "alpha1": (0.0, 4.0),
            "alpha2": (2.0, 7.0),
            "m_break": (15.0, 40.0),
            "mu1": (7.0, 14.0),
            "sigma1": (0.5, 4.0),
            "lambda1": (0.01, 0.35),
            "mu2": (25.0, 45.0),
            "sigma2": (1.5, 8.0),
            "lambda2": (0.01, 0.25),
            "m_min": (3.0, 10.0),
            "m_max": (60.0, 110.0),
            "delta_m": (0.0, 8.0),
            "beta_q": (-1.0, 4.0),
            "kappa": (0.0, 5.0),
            "omega_m": (0.15, 0.50),
        },
        mass_model="bpl_2p",
    ),
}
