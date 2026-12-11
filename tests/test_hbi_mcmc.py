"""Unit tests for FastDeterministicPDet and High-D MCMCHBI against GridHBI2D."""

import numpy as np

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi import GridHBI2D
from spectral_siren_npe.hbi_mcmc import MCMCHBI
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.selection import (
    DetectorSNRModel,
    FastDeterministicPDet,
    PopulationSelectionIntegrator,
)
from spectral_siren_npe.simulator import CatalogSimulator


def test_fast_deterministic_pdet_accuracy():
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel.from_yaml("configs/o4a_selection_calibrated.yaml")

    ref_plp = FastDeterministicPDet(cosmo, snr_model, z_max=4.0, mass_model_name="pl_peak", n_z=128, n_m1=160, n_q=24)
    fast_plp = FastDeterministicPDet(cosmo, snr_model, z_max=4.0, mass_model_name="pl_peak")

    rng = np.random.default_rng(123)
    prior_c = STAGE_PRIORS["stage_c"]
    thetas = prior_c.sample(rng, 8)
    for th in thetas:
        p = prior_c.to_param_dict(th)
        pf = fast_plp.p_det(p)
        pr = ref_plp.p_det(p)
        rel_err = abs(pf - pr) / max(pr, 1e-12)
        assert rel_err < 0.001, f"pl_peak FastPDet rel_err={rel_err:.5%} (pf={pf:.6e}, pr={pr:.6e})"

    # Pure Power-Law points
    ref_ppl = FastDeterministicPDet(cosmo, snr_model, z_max=4.0, mass_model_name="pure_pl", n_z=128, n_m1=160, n_q=24)
    fast_ppl = FastDeterministicPDet(cosmo, snr_model, z_max=4.0, mass_model_name="pure_pl")
    prior_ppl = STAGE_PRIORS["pure_pl_free"]
    for th in prior_ppl.sample(rng, 4):
        p = prior_ppl.to_param_dict(th)
        pf = fast_ppl.p_det(p)
        pr = ref_ppl.p_det(p)
        rel_err = abs(pf - pr) / max(pr, 1e-12)
        assert rel_err < 0.001, f"pure_pl FastPDet rel_err={rel_err:.5%}"

    # Verify MCMCHBI flat-1D mass PDF & fast O(1) log_likelihood matches exact MassModel/RedshiftRateModel
    noise = ObservationNoiseKernel()
    mcmc = MCMCHBI(cosmo, snr_model, noise, prior=prior_c, z_max=4.0)
    p0 = prior_c.to_param_dict(thetas[0])
    m1_test = np.linspace(p0["m_min"] + 0.01, p0["m_max"] - 0.01, 50)
    q_test = np.linspace(0.25, 0.99, 50)
    exact_pm = mcmc.mass_model.pdf_m1_q(
        m1_test, q_test, alpha=p0["alpha"], m_min=p0["m_min"], m_max=p0["m_max"],
        lambda_peak=p0["lambda_peak"], mu_m=p0["mu_m"], sigma_m=p0["sigma_m"],
        delta_m=p0["delta_m"], beta_q=p0["beta_q"],
    )
    fast_pm = mcmc._fast_pdf_m1_q_flat(m1_test, q_test, p0)
    max_rel_pm = float(np.max(np.abs(fast_pm - exact_pm) / np.maximum(exact_pm, 1e-12)))
    assert max_rel_pm < 1e-12, f"flat pdf_m1_q mismatch={max_rel_pm}"


def test_mcmc_hbi_matches_exact_grid_hbi_stage_a():
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel.from_yaml("configs/o4a_selection_calibrated.yaml")
    noise = ObservationNoiseKernel()
    prior_a = STAGE_PRIORS["stage_a"]
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0)

    rng = np.random.default_rng(2025)
    x_cat = sim.simulate_catalog(prior_a.to_param_dict([72.0, 35.0]), n_events=80, rng=rng)

    grid_hbi = GridHBI2D(cosmo, snr_model, noise, prior=prior_a, z_max=4.0, n_H0=80, n_mu=80)
    res_grid = grid_hbi.evaluate_posterior(x_cat)

    mcmc_hbi = MCMCHBI(cosmo, snr_model, noise, prior=prior_a, z_max=4.0)
    res_mcmc = mcmc_hbi.sample_posterior(
        x_cat, n_walkers=24, n_burn=200, n_steps=450, mcmc_seed=101
    )

    assert res_mcmc["farr_diagnostics"]["median_sigma_lnL"] == 0.0
    for p in ("H0", "mu_m"):
        sg = res_grid["summary"][p]
        sm = res_mcmc["summary"][p]
        med_err_sig = abs(sm["median"] - sg["median"]) / sg["std"]
        w68_rel = abs(sm["width68"] / sg["width68"] - 1.0)
        assert med_err_sig < 0.08, f"Stage A {p} MCMC vs Grid median err={med_err_sig:.3f} sig"
        assert w68_rel < 0.065, f"Stage A {p} MCMC vs Grid w68 rel err={w68_rel:.3f}"


def test_mcmc_hbi_stage_b_smoke_and_repeat_variance():
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel.from_yaml("configs/o4a_selection_calibrated.yaml")
    noise = ObservationNoiseKernel()
    prior_b = STAGE_PRIORS["stage_b"]
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0)

    rng = np.random.default_rng(314)
    x_cat = sim.simulate_catalog(prior_b.to_param_dict([70.0, 35.0, 3.4, 2.7]), n_events=60, rng=rng)

    mcmc_hbi = MCMCHBI(cosmo, snr_model, noise, prior=prior_b, z_max=4.0)
    pre = mcmc_hbi.precompute_event_nodes(x_cat)
    r1 = mcmc_hbi.sample_posterior(x_cat, n_walkers=24, n_burn=300, n_steps=600, mcmc_seed=11, precomp=pre)
    r2 = mcmc_hbi.sample_posterior(x_cat, n_walkers=24, n_burn=300, n_steps=600, mcmc_seed=22, precomp=pre)

    assert r1["farr_diagnostics"]["median_sigma_lnL"] == 0.0
    assert max(r1["split_rhat"].values()) < 1.07, f"split_rhat={r1['split_rhat']}"
    for p in prior_b.free_names:
        assert np.isfinite(r1["summary"][p]["median"])
        std_avg = 0.5 * (r1["summary"][p]["std"] + r2["summary"][p]["std"])
        shift_sig = abs(r1["summary"][p]["median"] - r2["summary"][p]["median"]) / std_avg
        assert shift_sig < 0.18, f"Stage B repeat MCMC shift {p}: {shift_sig:.3f} sig"

    # Stage C (10D, free m_min, m_max, delta_m) quadrature convergence check
    prior_c = STAGE_PRIORS["stage_c"]
    th_c = prior_c.sample(np.random.default_rng(77), 1)[0]
    x_c = sim.simulate_catalog(prior_c.to_param_dict(th_c), n_events=30, rng=np.random.default_rng(88))
    mc_std = MCMCHBI(cosmo, snr_model, noise, prior=prior_c, z_max=4.0)
    mc_fine = MCMCHBI(
        cosmo, snr_model, noise, prior=prior_c, z_max=4.0,
        n_mc_core=9, n_mc_wing=5, n_q_nodes=11, n_dL_nodes=20, n_dL_knots=25, n_theta_k=28, n_rho_k=16,
    )
    ll_s, _ = mc_std.log_likelihood_and_ess(th_c, mc_std.precompute_event_nodes(x_c))
    ll_f, _ = mc_fine.log_likelihood_and_ess(th_c, mc_fine.precompute_event_nodes(x_c))
    assert np.isfinite(ll_s) and np.isfinite(ll_f)
    assert abs(ll_s - ll_f) < 0.20, f"Stage C 10D GL std vs fine diff={abs(ll_s - ll_f):.4f}"
