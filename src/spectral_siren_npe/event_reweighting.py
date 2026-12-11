"""Detector-frame importance weights for explicitly supported public PE priors."""

from __future__ import annotations

import re
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.special import logsumexp

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.populations import PowerLawPeakMassModel, RedshiftRateModel


PLANCK15_LAL_H0 = 67.90
PLANCK15_LAL_OMEGA_M = 0.3065


def prior_text(priors, name):
    if name not in priors:
        raise ValueError(f"Missing analytic prior for {name}")
    value = np.asarray(priors[name][()]).reshape(-1)
    if len(value) != 1:
        raise ValueError(f"Ambiguous analytic prior for {name}")
    return value[0].decode() if isinstance(value[0], bytes) else str(value[0])


def supported_prior(priors, name, cls):
    description = prior_text(priors, name)
    if description.split("(", 1)[0].rsplit(".", 1)[-1] != cls:
        raise ValueError(f"Unsupported prior for {name}: {description}")
    bounds = {key: float(value) for key, value in re.findall(
        r"\b(minimum|maximum)=([-+0-9.eE]+)", description,
    )}
    if len(bounds) != 2 or not bounds["minimum"] < bounds["maximum"]:
        raise ValueError(f"Missing or invalid prior bounds for {name}")
    return description, bounds["minimum"], bounds["maximum"]


@dataclass(frozen=True)
class DetectorFramePESamples:
    m1: np.ndarray
    q: np.ndarray
    distance: np.ndarray
    log_prior_relative: np.ndarray

    @classmethod
    def from_hdf5(cls, path, waveform, cosmo: CosmologyTable):
        """Only use recognized Bilby mass and distance factors with fixed nuisance priors."""
        with h5py.File(path) as handle:
            group = handle[waveform]
            posterior = group["posterior_samples"]
            analytic = group["priors/analytic"]
            fields = ("mass_1", "mass_2", "luminosity_distance", "chirp_mass", "mass_ratio")
            samples = posterior.fields(fields)[:]
            _, chirp_lo, chirp_hi = supported_prior(analytic, "chirp_mass", "UniformInComponentsChirpMass")
            _, q_lo, q_hi = supported_prior(analytic, "mass_ratio", "UniformInComponentsMassRatio")
            desc, d_lo, d_hi = supported_prior(analytic, "luminosity_distance", "UniformSourceFrame")
            for body in (1, 2):
                _, a_lo, a_hi = supported_prior(analytic, f"a_{body}", "Uniform")
                _, tilt_lo, tilt_hi = supported_prior(analytic, f"tilt_{body}", "Sine")
                if not np.allclose([a_lo, a_hi, tilt_lo, tilt_hi], [0.0, 0.99, 0.0, np.pi]):
                    raise ValueError("Spin priors differ from the matched nuisance factors")
        if not re.search(r"\bcosmology=['\"]Planck15_LAL['\"]", desc):
            raise ValueError("Unsupported PE distance-prior cosmology")
        for name, lo, hi in (("chirp_mass", chirp_lo, chirp_hi), ("mass_ratio", q_lo, q_hi),
                             ("luminosity_distance", d_lo, d_hi)):
            column = samples[name]
            if not np.all(np.isfinite(column) & (column >= lo - 1e-8) & (column <= hi + 1e-8)):
                raise ValueError(f"Posterior samples fall outside the declared {name} support")
        q = samples["mass_2"] / samples["mass_1"]
        if not np.allclose(samples["mass_ratio"], q, rtol=1e-6) or np.any(q <= 0) or len(q) == 0:
            raise ValueError("Detector-frame mass ratio disagrees with the component masses")
        distance = samples["luminosity_distance"]
        z = cosmo.z_from_dL_gw(distance, PLANCK15_LAL_H0, PLANCK15_LAL_OMEGA_M)
        distance_prior = cosmo.dVc_dz_tilde(z, PLANCK15_LAL_OMEGA_M) / (
            (1 + z) * cosmo.ddL_em_dz(z, PLANCK15_LAL_H0, PLANCK15_LAL_OMEGA_M)
        )
        # The component-mass prior is constant on its event-specific support.
        # Its normalization and the distance-prior normalization cancel in relative likelihoods.
        if not np.all(np.isfinite(distance_prior) & (distance_prior > 0)):
            raise ValueError("Invalid PE distance-prior density")
        return cls(samples["mass_1"], q, distance, np.log(distance_prior))

    def relative_log_evidence(self, params, cosmo, mass_model: PowerLawPeakMassModel, rate: RedshiftRateModel):
        """Return log mean importance weight and Kish ESS for one event."""
        h0, omega_m, xi0 = (params[name] for name in ("H0", "omega_m", "xi0"))
        z = cosmo.z_from_dL_gw(self.distance, h0, omega_m, xi0, z_upper=rate.z_max)
        valid = np.isfinite(z)
        log_weights = np.full_like(self.distance, -np.inf, dtype=float)
        z = z[valid]
        m1 = self.m1[valid] / (1 + z)
        mass_params = ("alpha", "m_min", "m_max", "lambda_peak", "mu_m", "sigma_m", "delta_m", "beta_q")
        mass_density = mass_model.pdf_m1_q(m1, self.q[valid], **{key: params[key] for key in mass_params})
        population = mass_density * rate.pdf(z, omega_m, params["kappa"])
        jacobian = m1 * (1 + z) ** 2 * cosmo.ddL_gw_dz(z, h0, omega_m, xi0)
        with np.errstate(divide="ignore"):
            log_weights[valid] = np.log(population / jacobian) - self.log_prior_relative[valid]
        norm = logsumexp(log_weights)
        if not np.isfinite(norm):
            return -np.inf, 0.0
        return float(norm - np.log(len(log_weights))), float(np.exp(2 * norm - logsumexp(2 * log_weights)))
