"""Regression checks for density normalization and subset prior removal."""

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal
from zuko.distributions import NormalizingFlow
from zuko.transforms import IdentityTransform

from spectral_siren_npe.latent_calibration import LatentGaussianNPE
from spectral_siren_npe.recombination import product_log_density, recombine_summary_posteriors


class UnitIntervalHead(nn.Module):
    transform_mode = "probit"
    theta_dim = 1

    def __init__(self):
        super().__init__()
        self.register_buffer("low", torch.tensor([0.0]))
        self.register_buffer("high", torch.tensor([1.0]))
        self.register_buffer("log_span_sum", torch.tensor(0.0))

    def to_u(self, theta):
        return math.sqrt(2) * torch.erfinv(2 * theta.clamp(1e-6, 1 - 1e-6) - 1)

    def to_theta(self, u):
        return 0.5 * (1 + torch.erf(u / math.sqrt(2)))

    def flow(self, context):
        base = Independent(Normal(torch.zeros_like(context), torch.ones_like(context)), 1)
        return NormalizingFlow(IdentityTransform(), base)


class UnitIntervalNPE(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = UnitIntervalHead()

    def encode(self, inputs):
        return inputs


def test_calibrated_density_is_normalized_in_physical_coordinates():
    correction = LatentGaussianNPE(UnitIntervalNPE(), [0], [1], [[0.18], [0.0]], [[0.83]])
    grid = torch.linspace(1e-5, 1 - 1e-5, 6000)
    density = correction.log_prob(grid[:, None, None], torch.zeros(1, 1)).exp()[:, 0]
    torch.testing.assert_close(torch.trapezoid(density, grid), torch.tensor(1.0), atol=5e-4, rtol=0.0)
    assert correction.log_prob(torch.tensor([[-0.1]]), torch.zeros(1, 1)).item() == -np.inf


def test_recombining_uninformative_subsets_recovers_uniform_prior():
    torch.manual_seed(203)
    probes = torch.tensor([[[-1.0], [-0.4]], [[0.3], [1.4]]])
    base = Normal(0, 1).log_prob(probes[..., 0])
    torch.testing.assert_close(product_log_density(base[..., None].expand(-1, -1, 5), probes), base)
    samples, ess, _ = recombine_summary_posteriors(UnitIntervalNPE(), torch.zeros(4, 5, 1), 2000)
    assert samples.shape == (4, 2000, 1)
    assert bool((ess > 1000).all())
    torch.testing.assert_close(samples.mean(dim=1), torch.full((4, 1), 0.5), atol=0.035, rtol=0.0)
