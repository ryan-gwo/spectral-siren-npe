"""Flat LambdaCDM and modified GW propagation cosmology utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import RectBivariateSpline

C_KM_S: float = 299792.458


class CosmologyTable:
    """Precomputed 2D spline table for flat LambdaCDM + modified GW propagation.

    Interpolates f(z, Omega_m) = d_C_tilde(z; Omega_m) / z using a cubic
    bivariate spline so relative precision holds down to z -> 0, with analytical
    derivatives and safeguarded vectorized Newton inversion for z(d_L^GW).
    """

    def __init__(
        self,
        z_max: float = 10.5,
        n_z: int = 2000,
        om_min: float = 0.02,
        om_max: float = 1.0,
        n_om: int = 120,
        gl_order: int = 16,
    ) -> None:
        self.z_max = float(z_max)
        self.om_min = float(om_min)
        self.om_max = float(om_max)

        # Stretched z grid with higher resolution at low redshift.
        u = np.linspace(0.0, 1.0, int(n_z), dtype=np.float64)
        self.z_grid = self.z_max * (0.25 * u + 0.75 * (u ** 2))
        self.om_grid = np.linspace(self.om_min, self.om_max, int(n_om), dtype=np.float64)

        gl_x, gl_w = np.polynomial.legendre.leggauss(int(gl_order))
        # Midpoints and half-widths for each sub-interval [z_k, z_{k+1}]
        z_left = self.z_grid[:-1, None]
        z_right = self.z_grid[1:, None]
        half_w = 0.5 * (z_right - z_left)
        mid = 0.5 * (z_right + z_left)
        z_quad = mid + half_w * gl_x[None, :]  # (n_z - 1, gl_order)

        # Integrate 1 / E(z; om) on every interval for every om_grid value.
        om_col = self.om_grid[:, None, None]  # (n_om, 1, 1)
        ez_quad = np.sqrt(om_col * ((1.0 + z_quad[None, :, :]) ** 3) + (1.0 - om_col))
        d_int = np.sum((half_w[None, :, :] / ez_quad) * gl_w[None, None, :], axis=-1)  # (n_om, n_z - 1)

        dc_tilde = np.zeros((self.om_grid.size, self.z_grid.size), dtype=np.float64)
        dc_tilde[:, 1:] = np.cumsum(d_int, axis=1)

        # Store f(z, om) = d_C_tilde / z, which smoothly approaches 1 at z -> 0.
        f_table = np.ones_like(dc_tilde)
        f_table[:, 1:] = dc_tilde[:, 1:] / self.z_grid[None, 1:]

        # RectBivariateSpline expects (x, y, z) with shape (len(x), len(y)).
        self._f_spline = RectBivariateSpline(
            self.z_grid, self.om_grid, f_table.T, kx=3, ky=3
        )

    @staticmethod
    def E(z: ArrayLike, omega_m: ArrayLike) -> np.ndarray:
        z_arr = np.asarray(z, dtype=np.float64)
        om_arr = np.asarray(omega_m, dtype=np.float64)
        return np.sqrt(om_arr * ((1.0 + z_arr) ** 3) + (1.0 - om_arr))

    def d_C_tilde(self, z: ArrayLike, omega_m: ArrayLike) -> np.ndarray:
        """Dimensionless comoving distance integral_0^z dz' / E(z')."""
        z_arr, om_arr = np.broadcast_arrays(
            np.asarray(z, dtype=np.float64), np.asarray(omega_m, dtype=np.float64)
        )
        shape = z_arr.shape
        z_flat = z_arr.ravel()
        om_flat = om_arr.ravel()
        if np.any(z_flat < 0.0) or np.any(z_flat > self.z_max + 1e-9):
            raise ValueError(
                f"Redshift z out of spline bounds [0, {self.z_max}]: "
                f"[{z_flat.min()}, {z_flat.max()}]"
            )
        if np.any(om_flat < self.om_min - 1e-9) or np.any(om_flat > self.om_max + 1e-9):
            raise ValueError(
                f"Omega_m out of spline bounds [{self.om_min}, {self.om_max}]: "
                f"[{om_flat.min()}, {om_flat.max()}]"
            )
        z_clip = np.clip(z_flat, 0.0, self.z_max)
        om_clip = np.clip(om_flat, self.om_min, self.om_max)
        f_vals = self._f_spline.ev(z_clip, om_clip)
        res = (z_clip * f_vals).reshape(shape)
        return res

    def d_L_em(
        self, z: ArrayLike, H0: ArrayLike, omega_m: ArrayLike = 0.315
    ) -> np.ndarray:
        """Electromagnetic luminosity distance in Mpc."""
        z_arr = np.asarray(z, dtype=np.float64)
        H0_arr = np.asarray(H0, dtype=np.float64)
        return (C_KM_S / H0_arr) * (1.0 + z_arr) * self.d_C_tilde(z_arr, omega_m)

    @staticmethod
    def gw_propagation_factor(
        z: ArrayLike, xi0: ArrayLike = 1.0, n: float = 1.91
    ) -> np.ndarray:
        """Modified GW propagation ratio d_L^GW / d_L^EM."""
        z_arr = np.asarray(z, dtype=np.float64)
        xi0_arr = np.asarray(xi0, dtype=np.float64)
        return xi0_arr + (1.0 - xi0_arr) * ((1.0 + z_arr) ** (-n))

    def d_L_gw(
        self,
        z: ArrayLike,
        H0: ArrayLike,
        omega_m: ArrayLike = 0.315,
        xi0: ArrayLike = 1.0,
        n: float = 1.91,
    ) -> np.ndarray:
        """Gravitational-wave luminosity distance d_L^GW in Mpc."""
        d_em = self.d_L_em(z, H0, omega_m)
        return d_em * self.gw_propagation_factor(z, xi0=xi0, n=n)

    def ddL_em_dz(
        self, z: ArrayLike, H0: ArrayLike, omega_m: ArrayLike = 0.315
    ) -> np.ndarray:
        """Exact analytical derivative d(d_L^EM) / dz in Mpc."""
        z_arr = np.asarray(z, dtype=np.float64)
        H0_arr = np.asarray(H0, dtype=np.float64)
        dc = self.d_C_tilde(z_arr, omega_m)
        ez = self.E(z_arr, omega_m)
        return (C_KM_S / H0_arr) * (dc + (1.0 + z_arr) / ez)

    def ddL_gw_dz(
        self,
        z: ArrayLike,
        H0: ArrayLike,
        omega_m: ArrayLike = 0.315,
        xi0: ArrayLike = 1.0,
        n: float = 1.91,
    ) -> np.ndarray:
        """Exact analytical derivative d(d_L^GW) / dz in Mpc."""
        z_arr = np.asarray(z, dtype=np.float64)
        xi0_arr = np.asarray(xi0, dtype=np.float64)
        d_em = self.d_L_em(z_arr, H0, omega_m)
        dd_em = self.ddL_em_dz(z_arr, H0, omega_m)
        g = xi0_arr + (1.0 - xi0_arr) * ((1.0 + z_arr) ** (-n))
        dg_dz = -n * (1.0 - xi0_arr) * ((1.0 + z_arr) ** (-n - 1.0))
        return dd_em * g + d_em * dg_dz

    def dVc_dz_tilde(self, z: ArrayLike, omega_m: ArrayLike = 0.315) -> np.ndarray:
        """Dimensionless comoving volume element d_C_tilde^2 / E(z)."""
        dc = self.d_C_tilde(z, omega_m)
        ez = self.E(z, omega_m)
        return (dc ** 2) / ez

    def dVc_dz(
        self, z: ArrayLike, H0: ArrayLike, omega_m: ArrayLike = 0.315
    ) -> np.ndarray:
        """Differential comoving volume dV_c / dz in Mpc^3."""
        H0_arr = np.asarray(H0, dtype=np.float64)
        return 4.0 * np.pi * ((C_KM_S / H0_arr) ** 3) * self.dVc_dz_tilde(z, omega_m)

    def z_from_dL_gw(
        self,
        dL_gw: ArrayLike,
        H0: ArrayLike,
        omega_m: ArrayLike = 0.315,
        xi0: ArrayLike = 1.0,
        n: float = 1.91,
        z_upper: float | None = None,
        tol: float = 1e-11,
        max_iter: int = 16,
    ) -> np.ndarray:
        """Invert d_L^GW(z) -> z using coarse bracketing + safeguarded Newton-Raphson.

        Returns NaN where dL_gw is outside [0, d_L^GW(z_upper)].
        """
        z_hi_limit = self.z_max if z_upper is None else float(z_upper)
        dL_in = np.asarray(dL_gw, dtype=np.float64)
        scalar_cosmo = (
            np.ndim(H0) == 0 and np.ndim(omega_m) == 0 and np.ndim(xi0) == 0
        )
        if scalar_cosmo:
            h_val = float(H0)
            om_val = float(omega_m)
            xi_val = float(xi0)
            orig_shape = dL_in.shape
            dL_flat = dL_in.ravel()
            z_nodes = np.linspace(0.0, z_hi_limit, 129, dtype=np.float64)
            dL_nodes = self.d_L_gw(z_nodes, h_val, om_val, xi_val, n=n)
            dL_max_allowed = float(dL_nodes[-1])
            valid = (dL_flat >= 0.0) & (dL_flat <= dL_max_allowed)
            z_out = np.full_like(dL_flat, np.nan)
            if not np.any(valid):
                return z_out.reshape(orig_shape)
            dv = dL_flat[valid]
            z = np.interp(dv, dL_nodes, z_nodes)
            idx_hi = np.clip(np.searchsorted(dL_nodes, dv, side="right"), 1, z_nodes.size - 1)
            z_lo = z_nodes[idx_hi - 1].copy()
            z_hi = z_nodes[idx_hi].copy()
            for _ in range(max_iter):
                f_val = self.d_L_gw(z, h_val, om_val, xi_val, n=n) - dv
                df = self.ddL_gw_dz(z, h_val, om_val, xi_val, n=n)
                z_lo = np.where(f_val < 0.0, z, z_lo)
                z_hi = np.where(f_val > 0.0, z, z_hi)
                delta = np.where(df > 0.0, f_val / df, 0.0)
                converged = np.abs(delta) <= tol
                z_newt = z - delta
                use_newt = (~converged) & (df > 0.0) & (z_newt >= z_lo) & (z_newt <= z_hi)
                z_next = np.where(converged, z, np.where(use_newt, z_newt, 0.5 * (z_lo + z_hi)))
                step = np.max(np.abs(z_next - z))
                z = z_next
                if step < tol and np.all(converged | ((z_hi - z_lo) < tol)):
                    break
            z_out[valid] = np.where(dv == 0.0, 0.0, z)
            return z_out.reshape(orig_shape)

        dL_arr, H0_arr, om_arr, xi0_arr = np.broadcast_arrays(
            dL_in,
            np.asarray(H0, dtype=np.float64),
            np.asarray(omega_m, dtype=np.float64),
            np.asarray(xi0, dtype=np.float64),
        )
        orig_shape = dL_arr.shape
        dL_flat = dL_arr.ravel()
        H0_flat = H0_arr.ravel()
        om_flat = om_arr.ravel()
        xi_flat = xi0_arr.ravel()

        dL_max_allowed = self.d_L_gw(
            np.full_like(dL_flat, z_hi_limit), H0_flat, om_flat, xi_flat, n=n
        )
        valid = (dL_flat >= 0.0) & (dL_flat <= dL_max_allowed)

        z_out = np.full_like(dL_flat, np.nan)
        if not np.any(valid):
            return z_out.reshape(orig_shape)

        dv = dL_flat[valid]
        hv = H0_flat[valid]
        ov = om_flat[valid]
        xv = xi_flat[valid]

        # Fast coarse bracket using 65 nodes on [0, z_hi_limit]
        z_nodes = np.linspace(0.0, z_hi_limit, 65, dtype=np.float64)
        # Shape (65, M_valid)
        dL_nodes = self.d_L_gw(
            z_nodes[:, None], hv[None, :], ov[None, :], xv[None, :], n=n
        )
        # Number of nodes strictly below dv gives left bracket index
        idx_hi = np.sum(dL_nodes < dv[None, :], axis=0)
        idx_hi = np.clip(idx_hi, 1, z_nodes.size - 1)
        idx_lo = idx_hi - 1

        z_lo = z_nodes[idx_lo].copy()
        z_hi = z_nodes[idx_hi].copy()
        dL_lo = dL_nodes[idx_lo, np.arange(dv.size)]
        dL_hi = dL_nodes[idx_hi, np.arange(dv.size)]
        frac = np.where(dL_hi > dL_lo, (dv - dL_lo) / (dL_hi - dL_lo), 0.5)
        z = z_lo + frac * (z_hi - z_lo)

        for _ in range(max_iter):
            f_val = self.d_L_gw(z, hv, ov, xv, n=n) - dv
            df = self.ddL_gw_dz(z, hv, ov, xv, n=n)
            # Only tighten bracket strictly; do not discard an already converged root
            z_lo = np.where(f_val < 0.0, z, z_lo)
            z_hi = np.where(f_val > 0.0, z, z_hi)
            delta = np.where(df > 0.0, f_val / df, 0.0)
            converged = np.abs(delta) <= tol
            z_newt = z - delta
            use_newt = (~converged) & (df > 0.0) & (z_newt >= z_lo) & (z_newt <= z_hi)
            z_next = np.where(converged, z, np.where(use_newt, z_newt, 0.5 * (z_lo + z_hi)))
            step = np.max(np.abs(z_next - z))
            z = z_next
            if step < tol and np.all(converged | ((z_hi - z_lo) < tol)):
                break

        z_out[valid] = np.where(dv == 0.0, 0.0, z)
        return z_out.reshape(orig_shape)

    def jacobian_src_m1q_to_det_mc_q_dL(
        self,
        q: ArrayLike,
        z: ArrayLike,
        H0: ArrayLike,
        omega_m: ArrayLike = 0.315,
        xi0: ArrayLike = 1.0,
        n: float = 1.91,
    ) -> np.ndarray:
        """Absolute Jacobian |d(Mc_det, q, dL_GW) / d(m1_src, q, z)|."""
        q_arr = np.asarray(q, dtype=np.float64)
        z_arr = np.asarray(z, dtype=np.float64)
        ddL = np.abs(self.ddL_gw_dz(z_arr, H0, omega_m, xi0=xi0, n=n))
        return (q_arr ** 0.6) / ((1.0 + q_arr) ** 0.2) * (1.0 + z_arr) * ddL

    def jacobian_src_m1m2_to_det_m1m2_dL(
        self,
        z: ArrayLike,
        H0: ArrayLike,
        omega_m: ArrayLike = 0.315,
        xi0: ArrayLike = 1.0,
        n: float = 1.91,
    ) -> np.ndarray:
        """Absolute Jacobian |d(m1_det, m2_det, dL_GW) / d(m1_src, m2_src, z)|."""
        z_arr = np.asarray(z, dtype=np.float64)
        ddL = np.abs(self.ddL_gw_dz(z_arr, H0, omega_m, xi0=xi0, n=n))
        return ((1.0 + z_arr) ** 2) * ddL

    def jacobian_src_m1q_to_det_m1m2_dL(
        self,
        m1_src: ArrayLike,
        z: ArrayLike,
        H0: ArrayLike,
        omega_m: ArrayLike = 0.315,
        xi0: ArrayLike = 1.0,
        n: float = 1.91,
    ) -> np.ndarray:
        """Absolute Jacobian |d(m1_det, m2_det, dL_GW) / d(m1_src, q, z)|."""
        m1_arr = np.asarray(m1_src, dtype=np.float64)
        z_arr = np.asarray(z, dtype=np.float64)
        ddL = np.abs(self.ddL_gw_dz(z_arr, H0, omega_m, xi0=xi0, n=n))
        return m1_arr * ((1.0 + z_arr) ** 2) * ddL
