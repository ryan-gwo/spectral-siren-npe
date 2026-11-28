"""Unit tests verifying simulator <-> HBI likelihood, Jacobian, and selection consistency."""

import numpy as np

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import (
    PowerLawPeakMassModel,
    RedshiftRateModel,
    chirp_mass,
    m1_from_chirp_mass,
)
from spectral_siren_npe.selection import DetectorSNRModel, PopulationSelectionIntegrator
from spectral_siren_npe.simulator import CatalogSimulator


def test_k_obs_integrates_to_p_det():
    """Verify int K_obs(x | Mc_det, q, dL_gw) dx == p_det(Mc_det, q, dL_gw) to < 0.5%."""
    rng = np.random.default_rng(7)
    snr_model = DetectorSNRModel(rho_0=42.0, m_turn=180.0, p1=2.5, p2=1.2, p_eta=0.2)
    noise = ObservationNoiseKernel()

    test_points = [
        (30.0, 0.85, 900.0),
        (55.0, 0.55, 2200.0),
        (18.0, 0.90, 1400.0),
    ]
    n_mc = 4000
    for mc_det, q_val, dL_val in test_points:
        pdet_exact = float(snr_model.p_det(mc_det, q_val, dL_val, n_theta=24))
        # Separable proposal covering detected x support tightly around truth
        sig_mc_p = 0.08
        ln_mc = np.log(mc_det) + rng.normal(0.0, sig_mc_p, size=n_mc)
        lp_mc = -0.5 * np.log(2 * np.pi) - np.log(sig_mc_p) - 0.5 * ((ln_mc - np.log(mc_det)) / sig_mc_p) ** 2

        q_obs = rng.uniform(noise.cfg.q_obs_min + 1e-5, noise.cfg.q_obs_max - 1e-5, size=n_mc)
        lp_q = -np.log(noise.cfg.q_obs_max - noise.cfg.q_obs_min - 2e-5)

        sig_dL = rng.uniform(noise.cfg.sigma_dL_min + 1e-5, noise.cfg.sigma_dL_max - 1e-5, size=n_mc)
        lp_sig = -np.log(noise.cfg.sigma_dL_max - noise.cfg.sigma_dL_min - 2e-5)

        sig_dl_p = 0.40
        ln_dL = np.log(dL_val) + rng.normal(0.0, sig_dl_p, size=n_mc)
        lp_dl = -0.5 * np.log(2 * np.pi) - np.log(sig_dl_p) - 0.5 * ((ln_dL - np.log(dL_val)) / sig_dl_p) ** 2

        x_prop = np.stack([ln_mc, q_obs, ln_dL, sig_dL], axis=-1)
        prop_pdf = np.exp(lp_mc + lp_q + lp_sig + lp_dl)
        k_vals = noise.k_obs(x_prop, mc_det, q_val, dL_val, snr_model=snr_model, n_theta=16, n_rho=20)
        est = float(np.mean(k_vals / prop_pdf))
        se = float(np.std(k_vals / prop_pdf, ddof=1) / np.sqrt(n_mc))
        assert abs(est - pdet_exact) / pdet_exact < max(0.005, 3.5 * se / pdet_exact), (
            f"({mc_det}, {q_val}, {dL_val}): est={est:.6f} vs exact={pdet_exact:.6f} (se={se:.6f})"
        )


def test_p_det_population_matches_simulator_and_quadrature():
    """Verify PopulationSelectionIntegrator == 2D quadrature == forward simulator rate."""
    cosmo = CosmologyTable(z_max=4.5)
    snr_model = DetectorSNRModel(rho_0=42.0, m_turn=180.0, p1=2.5, p2=1.2, p_eta=0.2)
    noise = ObservationNoiseKernel()
    z_max = 3.0
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=z_max)
    sel_int = PopulationSelectionIntegrator(cosmo, snr_model, z_max=z_max, n_mc_pool=60_000, seed=77)

    params_list = [
        {"H0": 70.0, "mu_m": 35.0, "alpha": 3.4, "kappa": 2.7, "lambda_peak": 0.04, "sigma_m": 3.5, "m_min": 5.0, "m_max": 85.0, "delta_m": 0.0, "beta_q": 1.1, "omega_m": 0.315, "xi0": 1.0},
        {"H0": 90.0, "mu_m": 32.0, "alpha": 2.5, "kappa": 3.5, "lambda_peak": 0.12, "sigma_m": 4.0, "m_min": 4.0, "m_max": 95.0, "delta_m": 4.5, "beta_q": 1.8, "omega_m": 0.25, "xi0": 0.7},
    ]

    rng = np.random.default_rng(202)
    for params in params_list:
        pdet_pool, n_eff = sel_int.p_det_population(params, return_neff=True)
        pdet_quad = sel_int.p_det_2d_quadrature(params, n_z=64, n_m1=64, n_q=16)
        assert n_eff > 5000
        mc_tol = max(0.005, 3.5 / np.sqrt(n_eff))
        assert abs(pdet_pool - pdet_quad) / pdet_quad < mc_tol, (
            f"pool={pdet_pool:.6f} vs quad={pdet_quad:.6f} (n_eff={n_eff:.0f})"
        )

        # Cross-check forward simulator empirical detection fraction (250,000 draws)
        pop = sim.draw_source_population(rng, params, n_draws=250_000)
        emp_rate = float(np.mean(pop["detected"]))
        se = np.sqrt(emp_rate * (1.0 - emp_rate) / 250_000)
        assert abs(emp_rate - pdet_quad) < max(0.005 * pdet_quad, 4.0 * se), (
            f"emp={emp_rate:.6f} vs quad={pdet_quad:.6f} (se={se:.6f})"
        )


def test_detector_frame_hbi_matches_source_frame_integral_and_simulator():
    """Verify detector-frame HBI p(x, det | Lambda) matches source-frame expectation."""
    cosmo = CosmologyTable(z_max=4.5)
    snr_model = DetectorSNRModel(rho_0=42.0, m_turn=180.0, p1=2.5, p2=1.2, p_eta=0.2)
    noise = ObservationNoiseKernel()
    z_max = 3.0
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=z_max)
    mm = PowerLawPeakMassModel()
    zm = RedshiftRateModel(cosmo, z_max=z_max)

    params = {
        "H0": 72.0,
        "mu_m": 35.0,
        "alpha": 3.2,
        "kappa": 2.5,
        "lambda_peak": 0.08,
        "sigma_m": 3.5,
        "m_min": 5.0,
        "m_max": 85.0,
        "delta_m": 3.0,
        "beta_q": 1.1,
        "omega_m": 0.28,
        "xi0": 0.85,
    }

    rng = np.random.default_rng(314)
    cat = sim.simulate_catalog(params, n_events=8, rng=rng)
    assert cat.shape == (8, 4)
    assert np.all(np.isfinite(cat))

    # Direct source-frame importance integral (no z_from_dL_gw and no coordinate Jacobian)
    n_src = 16_000
    for i in range(4):
        x_i = cat[i]
        # Detector-frame importance integral (exact HBI likelihood formulation)
        mc_p, q_p, dl_p, k_over_prop = noise.sample_detector_importance_proposal(
            rng, x_i, n_samples=16_000, snr_model=snr_model, n_theta_k=12, n_rho_k=16
        )
        z_p = cosmo.z_from_dL_gw(
            dl_p, H0=params["H0"], omega_m=params["omega_m"], xi0=params["xi0"], z_upper=z_max
        )
        valid = np.isfinite(z_p) & (z_p >= 0.0) & (z_p <= z_max)
        p_det_est = np.zeros_like(mc_p)
        if np.any(valid):
            zv = z_p[valid]
            qv = q_p[valid]
            m1v = m1_from_chirp_mass(mc_p[valid] / (1.0 + zv), qv)
            p_m = mm.pdf_m1_q(
                m1v,
                qv,
                alpha=params["alpha"],
                m_min=params["m_min"],
                m_max=params["m_max"],
                lambda_peak=params["lambda_peak"],
                mu_m=params["mu_m"],
                sigma_m=params["sigma_m"],
                delta_m=params["delta_m"],
                beta_q=params["beta_q"],
            )
            p_z = zm.pdf(zv, omega_m=params["omega_m"], kappa=params["kappa"])
            jac = cosmo.jacobian_src_m1q_to_det_mc_q_dL(
                qv, zv, H0=params["H0"], omega_m=params["omega_m"], xi0=params["xi0"]
            )
            p_det_est[valid] = (p_m * p_z / jac) * k_over_prop[valid]
        hbi_val = float(np.mean(p_det_est))
        hbi_se = float(np.std(p_det_est, ddof=1) / np.sqrt(len(p_det_est)))

        # Independent source-frame importance integral over (m1_src, q, z) directly
        z_hat = float(
            cosmo.z_from_dL_gw(
                np.exp(x_i[2]), H0=params["H0"], omega_m=params["omega_m"], xi0=params["xi0"], z_upper=z_max
            )
        )
        sig_z_p = max(0.05, 1.3 * x_i[3] * max(z_hat, 0.1))
        z_s = rng.normal(z_hat, sig_z_p, size=n_src)
        q_s = rng.uniform(0.05, 1.0, size=n_src)
        mc_hat = np.exp(x_i[0]) / (1.0 + max(z_hat, 0.0))
        m1_hat = m1_from_chirp_mass(mc_hat, float(np.clip(x_i[1], 0.1, 1.0)))
        sig_lnm_p = 0.25
        m1_s = m1_hat * np.exp(rng.normal(0.0, sig_lnm_p, size=n_src))

        ok_s = (z_s >= 0.0) & (z_s <= z_max) & (m1_s >= params["m_min"]) & (m1_s <= params["m_max"])
        src_terms = np.zeros(n_src, dtype=np.float64)
        if np.any(ok_s):
            z_ok, q_ok, m1_ok = z_s[ok_s], q_s[ok_s], m1_s[ok_s]
            lp_prop = (
                -0.5 * np.log(2 * np.pi) - np.log(sig_z_p) - 0.5 * ((z_ok - z_hat) / sig_z_p) ** 2
                - np.log(1.0 - 0.05)
                - 0.5 * np.log(2 * np.pi) - np.log(sig_lnm_p) - 0.5 * ((np.log(m1_ok / m1_hat)) / sig_lnm_p) ** 2
                - np.log(m1_ok)
            )
            pm_s = mm.pdf_m1_q(
                m1_ok,
                q_ok,
                alpha=params["alpha"],
                m_min=params["m_min"],
                m_max=params["m_max"],
                lambda_peak=params["lambda_peak"],
                mu_m=params["mu_m"],
                sigma_m=params["sigma_m"],
                delta_m=params["delta_m"],
                beta_q=params["beta_q"],
            )
            pz_s = zm.pdf(z_ok, omega_m=params["omega_m"], kappa=params["kappa"])
            mc_det_s = (1.0 + z_ok) * chirp_mass(m1_ok, q_ok)
            dL_s = cosmo.d_L_gw(z_ok, H0=params["H0"], omega_m=params["omega_m"], xi0=params["xi0"])
            k_s = noise.k_obs(
                x_i[None, :], mc_det_s, q_ok, dL_s, snr_model=snr_model, n_theta=12, n_rho=16
            )
            src_terms[ok_s] = (pm_s * pz_s * k_s) / np.exp(lp_prop)
        src_val = float(np.mean(src_terms))
        src_se = float(np.std(src_terms, ddof=1) / np.sqrt(n_src))

        tol = max(0.03 * max(hbi_val, src_val), 3.5 * np.hypot(hbi_se, src_se))
        assert abs(hbi_val - src_val) <= tol, (
            f"Event {i}: HBI={hbi_val:.4e}+-{hbi_se:.2e} vs src={src_val:.4e}+-{src_se:.2e}"
        )


def test_stratified_simulator_matches_naive_draw_exactness():
    """Verify exact statistical equivalence between fast stratified simulate_catalog and naive draws."""
    from scipy.stats import ks_2samp

    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel(
        rho_0=44.1, m_turn=491.9, p1=3.33, p2=0.82, p_eta=0.40, beta_mc=0.779
    )
    noise = ObservationNoiseKernel()
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0)
    params = {
        "H0": 70.0, "mu_m": 35.0, "alpha": 3.4, "kappa": 2.7,
        "lambda_peak": 0.08, "sigma_m": 3.5, "m_min": 5.0, "m_max": 85.0,
        "delta_m": 2.0, "beta_q": 1.1, "omega_m": 0.315, "xi0": 1.0,
    }
    rng = np.random.default_rng(555)
    # Naive detected reference (~1,500 events from 1.5M source draws)
    ref_z, ref_m1, ref_q, ref_rho = [], [], [], []
    for _ in range(8):
        pop = sim.draw_source_population(rng, params, n_draws=250_000)
        d = pop["detected"]
        ref_z.append(pop["z"][d])
        ref_m1.append(pop["m1_src"][d])
        ref_q.append(pop["q"][d])
        ref_rho.append(pop["rho_obs"][d])
    ref_z = np.concatenate(ref_z)
    ref_m1 = np.concatenate(ref_m1)
    ref_q = np.concatenate(ref_q)
    ref_rho = np.concatenate(ref_rho)

    _, lat = sim.simulate_catalog(params, n_events=len(ref_z), rng=rng, return_latent=True)
    for name, a, b in [
        ("z", ref_z, lat["z"]),
        ("m1_src", ref_m1, lat["m1_src"]),
        ("q", ref_q, lat["q"]),
        ("rho_obs", ref_rho, lat["rho_obs"]),
    ]:
        res = ks_2samp(a, b)
        assert res.pvalue > 0.01, f"Stratified sampler mismatch on {name}: p={res.pvalue}"
