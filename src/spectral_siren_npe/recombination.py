"""Prior-corrected posterior recombination for disjoint fixed-size subcatalogs."""

from __future__ import annotations

import math

import torch
from torch.distributions import MultivariateNormal

from spectral_siren_npe.latent_calibration import LatentGaussianNPE


def log_standard_normal(values):
    return -0.5 * (math.log(2 * math.pi) + values.square()).sum(dim=-1)


def product_log_density(log_subsets, coordinates):
    """Densities in probit coordinates must remove K-1 transformed priors."""
    return log_subsets.sum(dim=-1) - (log_subsets.shape[-1] - 1) * log_standard_normal(coordinates)


@torch.no_grad()
def recombine_summary_posteriors(model, features, n_samples, n_importance=4096):
    """Return resampled joint draws, importance ESS and maximum normalized weight.

    Each input row consists of the summaries of K disjoint subcatalogs. An
    overdispersed Gaussian product proposal with a defensive prior component
    is used only for quadrature. Weights evaluate the actual subset flows.
    """
    batch, subsets, n_features = features.shape
    flat = features.reshape(batch * subsets, n_features)
    if isinstance(model, LatentGaussianNPE):
        head = model.model.head
        density = model.flow_distribution(flat)
    else:
        head = model.head
        density = head.flow(model.encode(flat))
    if head.transform_mode != "probit":
        raise ValueError("Recombination requires a probit flow")

    probe = density.sample((256,)).reshape(256, batch, subsets, head.theta_dim)
    locations = probe.mean(dim=0)
    residuals = (probe - locations).permute(1, 2, 3, 0)
    diag = torch.eye(head.theta_dim, dtype=probe.dtype, device=probe.device)
    covariances = residuals @ residuals.transpose(-1, -2) / (len(probe) - 1) + 0.02 * diag
    subset_precision = torch.linalg.inv(covariances)
    precision = subset_precision.sum(dim=1) - (subsets - 1) * diag
    eigenvalues, axes = torch.linalg.eigh(precision)
    covariance = (axes / eigenvalues.clamp_min(0.5)[:, None, :]) @ axes.transpose(-1, -2)
    center = (subset_precision @ locations.unsqueeze(-1)).sum(dim=1)
    center = (covariance @ center).squeeze(-1).clamp(-4.0, 4.0)
    proposal = MultivariateNormal(center, covariance_matrix=1.8 * covariance, validate_args=False)
    n_prior = n_importance // 10
    coordinates = torch.cat([proposal.sample((n_importance - n_prior,)),
                             torch.randn((n_prior, batch, head.theta_dim), device=probe.device)], dim=0)
    prior_fraction = n_prior / n_importance
    log_q = torch.logaddexp(proposal.log_prob(coordinates) + math.log1p(-prior_fraction),
                           log_standard_normal(coordinates) + math.log(prior_fraction))
    tiled = coordinates[:, :, None, :].expand(-1, -1, subsets, -1)
    log_subsets = density.log_prob(tiled.reshape(n_importance, batch * subsets, head.theta_dim))
    log_target = product_log_density(log_subsets.reshape(n_importance, batch, subsets), coordinates)
    weights = torch.softmax(log_target - log_q, dim=0).T
    ess = weights.square().sum(dim=-1).reciprocal()
    indices = torch.multinomial(weights, n_samples, replacement=True)
    draws = coordinates.transpose(0, 1).gather(1, indices[:, :, None].expand(-1, -1, head.theta_dim))
    return head.to_theta(draws), ess, weights.max(dim=-1).values
