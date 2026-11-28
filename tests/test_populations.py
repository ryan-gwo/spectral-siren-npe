"""Unit tests for truncated mass spectra, redshift rate, and inverse-CDF sampling."""

import numpy as np
from scipy.integrate import quad
from scipy.stats import kstest

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.populations import (
    BrokenPowerLawTwoPeaksMassModel,
    PairingMassModel,
    PowerLawPeakMassModel,
    PurePowerLawMassModel,
    RedshiftRateModel,
    conditional_q_pdf,
    sample_conditional_q,
)


def test_pl_peak_normalization_corners():
    mm = PowerLawPeakMassModel()
    cases = [
        {"alpha": 3.4, "m_min": 5.0, "m_max": 85.0, "lambda_peak": 0.04, "mu_m": 35.0, "sigma_m": 3.5, "delta_m": 0.0},
        {"alpha": 3.4, "m_min": 5.0, "m_max": 85.0, "lambda_peak": 0.04, "mu_m": 35.0, "sigma_m": 3.5, "delta_m": 4.8},
        {"alpha": 1.0, "m_min": 3.0, "m_max": 110.0, "lambda_peak": 0.25, "mu_m": 25.0, "sigma_m": 8.0, "delta_m": 8.0},
        {"alpha": 5.0, "m_min": 10.0, "m_max": 60.0, "lambda_peak": 0.01, "mu_m": 45.0, "sigma_m": 1.5, "delta_m": 6.0},
    ]
    for kw in cases:
        integral, _ = quad(
            lambda m: float(mm.pdf_m1(m, **kw)),
            kw["m_min"],
            kw["m_max"],
            points=[kw["m_min"] + kw["delta_m"], kw["mu_m"]] if kw["delta_m"] > 0 else [kw["mu_m"]],
            epsabs=1e-11,
            epsrel=1e-11,
        )
        assert abs(integral - 1.0) < 1e-9, f"Integral={integral} for {kw}"


def test_conditional_q_normalization_including_beta_minus_one():
    m1 = 38.0
    m_min = 5.0
    for beta_q in (-1.0, -0.9999999, 0.0, 1.1, 4.0):
        integral, _ = quad(
            lambda q: float(conditional_q_pdf(q, m1, m_min, beta_q)),
            m_min / m1,
            1.0,
            epsabs=1e-11,
            epsrel=1e-11,
        )
        assert abs(integral - 1.0) < 1e-9, f"beta_q={beta_q}, integral={integral}"


def test_pure_pl_bpl2p_and_pairing_normalization():
    pure = PurePowerLawMassModel()
    int_pure, _ = quad(
        lambda m: float(pure.pdf_m1(m, alpha=2.8, m_min=4.0, m_max=90.0, delta_m=3.5)),
        4.0,
        90.0,
        points=[7.5],
        epsabs=1e-10,
        epsrel=1e-10,
    )
    assert abs(int_pure - 1.0) < 1e-9

    bpl = BrokenPowerLawTwoPeaksMassModel()
    kw_bpl = dict(
        alpha1=1.8,
        alpha2=4.2,
        m_break=25.0,
        m_min=4.0,
        m_max=95.0,
        lambda1=0.12,
        mu1=10.0,
        sigma1=1.5,
        lambda2=0.08,
        mu2=35.0,
        sigma2=4.0,
        delta_m=3.0,
    )
    int_bpl, _ = quad(
        lambda m: float(bpl.pdf_m1(m, **kw_bpl)),
        4.0,
        95.0,
        points=[7.0, 10.0, 25.0, 35.0],
        epsabs=1e-10,
        epsrel=1e-10,
    )
    assert abs(int_bpl - 1.0) < 1e-8

    # Pairing model 2D integral over m1 in [m_min, m_max], q in [m_min/m1, 1]
    base = PowerLawPeakMassModel()
    pairing = PairingMassModel(base, gl_order=32)
    gx, gw = np.polynomial.legendre.leggauss(32)
    m_min, m_max = 5.0, 75.0
    m1_nodes = 0.5 * (m_max - m_min) * gx + 0.5 * (m_max + m_min)
    w1 = 0.5 * (m_max - m_min) * gw
    q_lo = m_min / m1_nodes[:, None]
    q_nodes = 0.5 * (1.0 + q_lo) + 0.5 * (1.0 - q_lo) * gx[None, :]
    wq = 0.5 * (1.0 - q_lo) * gw[None, :]
    vals = pairing.pdf_m1_q(
        m1_nodes[:, None],
        q_nodes,
        m_min=m_min,
        m_max=m_max,
        beta_q=1.2,
        alpha=3.2,
        lambda_peak=0.05,
        mu_m=34.0,
        sigma_m=3.5,
        delta_m=2.0,
    )
    tot = float(np.sum(vals * wq * w1[:, None]))
    assert abs(tot - 1.0) < 1e-8


def test_sampling_ks_matches_pdfs():
    rng = np.random.default_rng(101)
    mm = PowerLawPeakMassModel()
    kw = dict(alpha=3.4, m_min=5.0, m_max=85.0, lambda_peak=0.10, mu_m=35.0, sigma_m=3.5, delta_m=4.5, beta_q=1.1)
    m1_s, q_s = mm.sample_m1_q(rng, 20_000, **kw)

    # Check m1 CDF via numerical grid
    grid = np.linspace(kw["m_min"], kw["m_max"], 2000)
    pdf_g = mm.pdf_m1(grid, **{k: v for k, v in kw.items() if k != "beta_q"})
    cdf_g = np.zeros_like(grid)
    cdf_g[1:] = np.cumsum(0.5 * (pdf_g[:-1] + pdf_g[1:]) * np.diff(grid))
    cdf_g /= cdf_g[-1]
    res_m1 = kstest(m1_s, lambda x: np.interp(x, grid, cdf_g))
    assert res_m1.pvalue > 0.01, f"m1 KS p={res_m1.pvalue}"

    # Check conditional q sampling at fixed m1 and beta_q=-1 and beta_q=2.5
    m1_fix = np.full(20_000, 35.0)
    for bq in (-1.0, 2.5):
        q_fix = sample_conditional_q(rng, m1_fix, 5.0, bq)
        qg = np.linspace(5.0 / 35.0, 1.0, 2000)
        pq = conditional_q_pdf(qg, 35.0, 5.0, bq)
        cq = np.zeros_like(qg)
        cq[1:] = np.cumsum(0.5 * (pq[:-1] + pq[1:]) * np.diff(qg))
        cq /= cq[-1]
        res_q = kstest(q_fix, lambda x: np.interp(x, qg, cq))
        assert res_q.pvalue > 0.01, f"q KS (beta_q={bq}) p={res_q.pvalue}"

    # Check high-kappa redshift sampling at kappa=5.0, z_max=4.0
    table = CosmologyTable(z_max=4.5)
    z_mod = RedshiftRateModel(table, z_max=4.0)
    for kappa in (0.0, 2.7, 5.0):
        zs = z_mod.sample(rng, 20_000, omega_m=0.315, kappa=kappa)
        zg = np.linspace(0.0, 4.0, 2000)
        pz = z_mod.pdf(zg, omega_m=0.315, kappa=kappa)
        cz = np.zeros_like(zg)
        cz[1:] = np.cumsum(0.5 * (pz[:-1] + pz[1:]) * np.diff(zg))
        cz /= cz[-1]
        res_z = kstest(zs, lambda x: np.interp(x, zg, cz))
        assert res_z.pvalue > 0.01, f"z KS (kappa={kappa}) p={res_z.pvalue}"
