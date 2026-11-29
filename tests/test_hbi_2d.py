"""Unit tests for deterministic 2D Grid HBI quadrature and grid refinement convergence."""

import numpy as np

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.hbi import GridHBI2D, run_grid_refinement_audit
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import STAGE_PRIORS
from spectral_siren_npe.selection import DetectorSNRModel
from spectral_siren_npe.simulator import CatalogSimulator


def test_grid_hbi_2d_quadrature_and_recovery():
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel(
        rho_0=44.1, m_turn=491.9, p1=3.33, p2=0.82, p_eta=0.40, beta_mc=0.779
    )
    noise = ObservationNoiseKernel()
    prior = STAGE_PRIORS["stage_a"]
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0)

    rng = np.random.default_rng(4242)
    true_params = prior.to_param_dict([72.0, 35.0])
    x_cat = sim.simulate_catalog(true_params, n_events=80, rng=rng)

    # Compare standard quadrature vs finer quadrature (verify < 1.0% across all metrics)
    hbi_std = GridHBI2D(
        cosmo, snr_model, noise, prior=prior, z_max=4.0,
        n_H0=80, n_mu=80, n_mc_core=7, n_mc_wing=5, n_q_nodes=10,
        n_dL_nodes=20, n_dL_knots=21, n_theta_k=24, n_rho_k=12,
    )
    hbi_fine = GridHBI2D(
        cosmo, snr_model, noise, prior=prior, z_max=4.0,
        n_H0=80, n_mu=80, n_mc_core=10, n_mc_wing=7, n_q_nodes=14,
        n_dL_nodes=28, n_dL_knots=29, n_theta_k=32, n_rho_k=16,
    )
    pre_std = hbi_std._build_catalog_quadrature_nodes(x_cat)
    pre_fine = hbi_fine._build_catalog_quadrature_nodes(x_cat)
    r_std = hbi_std.evaluate_posterior(x_cat, precomputed_nodes=pre_std)
    r_fine = hbi_fine.evaluate_posterior(x_cat, precomputed_nodes=pre_fine)

    for p in ("H0", "mu_m"):
        for stat in ("mean", "std", "median", "width68"):
            rel = abs(r_std["summary"][p][stat] - r_fine["summary"][p][stat]) / r_fine["summary"][p][stat]
            assert rel < 0.01, f"Quadrature mismatch {p}.{stat}: rel={rel:.4%}"

    # Verify truth recovered within 3 sigma
    assert abs(r_std["summary"]["H0"]["mean"] - 72.0) < 3.0 * r_std["summary"]["H0"]["std"]
    assert abs(r_std["summary"]["mu_m"]["mean"] - 35.0) < 3.0 * r_std["summary"]["mu_m"]["std"]


def test_grid_hbi_2d_refinement_convergence():
    cosmo = CosmologyTable(z_max=10.5, n_z=2000)
    snr_model = DetectorSNRModel(
        rho_0=44.1, m_turn=491.9, p1=3.33, p2=0.82, p_eta=0.40, beta_mc=0.779
    )
    noise = ObservationNoiseKernel()
    sim = CatalogSimulator(cosmo, snr_model, noise, z_max=4.0)
    rng = np.random.default_rng(789)
    x_cat = sim.simulate_catalog(STAGE_PRIORS["stage_a"].to_param_dict([70.0, 34.0]), n_events=60, rng=rng)

    audit = run_grid_refinement_audit(
        cosmo, snr_model, noise, [x_cat], z_max=4.0, resolutions=(40, 80, 160)
    )
    assert audit["overall_max_rel_err_finest"] < 0.01, (
        f"Grid refinement failed: {audit['max_rel_err_80_to_160']}"
    )
