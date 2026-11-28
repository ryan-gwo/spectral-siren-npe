"""Unit tests for cosmology spline accuracy, derivatives, inversion, and Jacobians."""

import astropy.units as u
from astropy.cosmology import FlatLambdaCDM
import numpy as np

from spectral_siren_npe.cosmology import CosmologyTable


def test_luminosity_distance_and_comoving_volume_vs_astropy():
    table = CosmologyTable(z_max=10.5, n_z=2000)
    z_vals = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0, 4.2, 7.0, 9.5])
    for H0 in (45.0, 70.0, 120.0):
        for om in (0.15, 0.315, 0.50, 0.90):
            cosmo_ref = FlatLambdaCDM(H0=H0, Om0=om)
            dL_ref = cosmo_ref.luminosity_distance(z_vals).to_value(u.Mpc)
            dL_got = table.d_L_em(z_vals, H0=H0, omega_m=om)
            rel_err_dL = np.max(np.abs(dL_got - dL_ref) / dL_ref)
            assert rel_err_dL < 1e-6, f"H0={H0}, om={om}, rel_err_dL={rel_err_dL}"

            dVc_ref = (
                4.0 * np.pi * cosmo_ref.differential_comoving_volume(z_vals).to_value(u.Mpc**3 / u.sr)
            )
            dVc_got = table.dVc_dz(z_vals, H0=H0, omega_m=om)
            rel_err_vc = np.max(np.abs(dVc_got - dVc_ref) / dVc_ref)
            assert rel_err_vc < 1e-6, f"H0={H0}, om={om}, rel_err_vc={rel_err_vc}"


def test_z_from_dL_gw_roundtrip():
    table = CosmologyTable(z_max=10.5, n_z=2000)
    z_true = np.linspace(1e-3, 9.5, 80)
    for H0 in (40.0, 70.0, 220.0):
        for om in (0.15, 0.315, 0.50):
            for xi0 in (0.3, 1.0, 3.0):
                dL = table.d_L_gw(z_true, H0=H0, omega_m=om, xi0=xi0)
                z_rec = table.z_from_dL_gw(dL, H0=H0, omega_m=om, xi0=xi0, z_upper=10.2)
                max_err = np.max(np.abs(z_rec - z_true))
                assert max_err < 1e-9, f"Round-trip failed: max_err={max_err}"


def test_derivatives_and_jacobians_finite_difference():
    table = CosmologyTable(z_max=4.5)
    z = np.array([0.05, 0.3, 1.1, 2.5])
    H0 = 68.5
    om = 0.28
    xi0 = 0.6
    eps = 1e-6

    ddL_num = (
        table.d_L_gw(z + eps, H0, om, xi0=xi0)
        - table.d_L_gw(z - eps, H0, om, xi0=xi0)
    ) / (2.0 * eps)
    ddL_ana = table.ddL_gw_dz(z, H0, om, xi0=xi0)
    assert np.max(np.abs(ddL_ana - ddL_num) / ddL_num) < 1e-6

    # Check determinant of 3x3 Jacobian numerically for (m1_src, q, z) -> (Mc_det, q, dL_GW)
    m1 = 35.0
    q = 0.72
    z0 = 0.65

    def fwd_mc_q_dl(v):
        m1_v, q_v, z_v = v
        mc_det = (1.0 + z_v) * m1_v * (q_v ** 0.6) / ((1.0 + q_v) ** 0.2)
        dl_v = float(table.d_L_gw(z_v, H0, om, xi0=xi0))
        return np.array([mc_det, q_v, dl_v])

    v0 = np.array([m1, q, z0])
    mat = np.zeros((3, 3))
    for j in range(3):
        dv = np.zeros(3)
        dv[j] = eps
        mat[:, j] = (fwd_mc_q_dl(v0 + dv) - fwd_mc_q_dl(v0 - dv)) / (2.0 * eps)
    det_num = abs(np.linalg.det(mat))
    det_ana = float(table.jacobian_src_m1q_to_det_mc_q_dL(q, z0, H0, om, xi0=xi0))
    assert abs(det_ana - det_num) / det_num < 1e-6

    # Check (m1_src, q, z) -> (m1_det, m2_det, dL_GW)
    def fwd_m1_m2_dl(v):
        m1_v, q_v, z_v = v
        return np.array([
            (1.0 + z_v) * m1_v,
            (1.0 + z_v) * m1_v * q_v,
            float(table.d_L_gw(z_v, H0, om, xi0=xi0)),
        ])

    mat2 = np.zeros((3, 3))
    for j in range(3):
        dv = np.zeros(3)
        dv[j] = eps
        mat2[:, j] = (fwd_m1_m2_dl(v0 + dv) - fwd_m1_m2_dl(v0 - dv)) / (2.0 * eps)
    det2_num = abs(np.linalg.det(mat2))
    det2_ana = float(table.jacobian_src_m1q_to_det_m1m2_dL(m1, z0, H0, om, xi0=xi0))
    assert abs(det2_ana - det2_num) / det2_num < 1e-6
