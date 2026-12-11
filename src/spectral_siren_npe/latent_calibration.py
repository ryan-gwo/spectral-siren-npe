"""Fit a normalized Gaussian correction in a trained probit NSF's latent space."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn
from torch.distributions import MultivariateNormal
from zuko.distributions import NormalizingFlow


class LatentGaussianNPE(nn.Module):
    """Keep the flow and replace its standard normal base using calibration catalogs."""

    def __init__(self, model: nn.Module, context_mean, context_std, coefficients, scale, scale_coefficients=None):
        super().__init__()
        if model.head.transform_mode != "probit":
            raise ValueError("Latent calibration requires a probit flow")
        self.model = model
        for name, value in (
            ("context_mean", context_mean), ("context_std", context_std),
            ("coefficients", coefficients), ("scale", scale),
        ):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.register_buffer("scale_coefficients", None if scale_coefficients is None else
                             torch.as_tensor(scale_coefficients, dtype=torch.float32))

    @staticmethod
    @torch.no_grad()
    def calibration_data(model: nn.Module, inputs: np.ndarray, truth: np.ndarray):
        """Encode each calibration catalog once for several candidate corrections."""
        model.eval()
        device = model.head.low.device
        contexts, latents = [], []
        for first in range(0, len(truth), 128):
            xb = torch.as_tensor(inputs[first:first + 128], device=device, dtype=torch.float32)
            tb = torch.as_tensor(truth[first:first + 128], device=device, dtype=torch.float32)
            context = model.encode(xb)
            latent = model.head.flow(context).transform(model.head.to_u(tb))
            contexts.append(context.cpu().numpy())
            latents.append(latent.cpu().numpy())
        return np.concatenate(contexts).astype(np.float64), np.concatenate(latents).astype(np.float64)

    @classmethod
    def fit(cls, model: nn.Module, inputs: np.ndarray, truth: np.ndarray, ridge: float | None,
            scale_ridge: float | None = None):
        return cls.fit_latents(model, *cls.calibration_data(model, inputs, truth), ridge, scale_ridge)

    @classmethod
    def fit_latents(cls, model, features, target, ridge, scale_ridge=None):
        """A missing ridge fits one Gaussian, otherwise its mean is linear in the context."""
        mean = features.mean(axis=0)
        std = np.maximum(features.std(axis=0), 1e-6)
        design = (features - mean) / std
        center = target.mean(axis=0)
        slopes = np.zeros((design.shape[1], target.shape[1]))
        if ridge is not None:
            penalty = np.eye(design.shape[1]) * ridge * len(design)
            slopes = np.linalg.solve(design.T @ design + penalty, design.T @ (target - center))
        residual = target - center - design @ slopes
        covariance = residual.T @ residual / len(residual)
        scale = np.linalg.cholesky(covariance + 1e-5 * np.eye(target.shape[1]))
        scale_slopes = None
        if scale_ridge is not None:
            augmented = np.column_stack((np.ones(len(design)), design))
            squared = np.linalg.solve(scale, residual.T).T ** 2

            def objective(flat):
                beta = flat.reshape(augmented.shape[1], target.shape[1])
                scale_raw = augmented @ beta
                # A bounded scale protects rare out-of-distribution contexts.
                log_sd = np.tanh(scale_raw)
                scaled = squared * np.exp(-2 * log_sd)
                penalty = 0.5 * scale_ridge * np.sum(beta[1:] ** 2)
                loss = (0.5 * scaled + log_sd).sum(axis=1).mean() + penalty
                gradient = augmented.T @ ((1 - scaled) * (1 - log_sd ** 2)) / len(augmented)
                gradient[1:] += scale_ridge * beta[1:]
                return loss, gradient.ravel()

            solution = minimize(objective, np.zeros(augmented.shape[1] * target.shape[1]),
                                method="L-BFGS-B", jac=True, options={"maxiter": 90})
            if not np.isfinite(solution.fun):
                raise ValueError("Nonfinite adaptive latent calibration objective")
            scale_slopes = solution.x.reshape(augmented.shape[1], target.shape[1])
        return cls(model, mean, std, np.vstack([center, slopes]), scale, scale_slopes).to(model.head.low.device).eval()

    def flow_distribution(self, inputs: torch.Tensor) -> NormalizingFlow:
        context = self.model.encode(inputs)
        control = (context - self.context_mean) / self.context_std
        location = self.coefficients[0] + control @ self.coefficients[1:]
        scale = self.scale
        if self.scale_coefficients is not None:
            log_scale = torch.tanh(self.scale_coefficients[0] + control @ self.scale_coefficients[1:])
            scale = scale * log_scale.exp()[:, None, :]
        return NormalizingFlow(
            self.model.head.flow(context).transform,
            MultivariateNormal(location, scale_tril=scale, validate_args=False),
        )

    @torch.no_grad()
    def sample_posterior(self, inputs: torch.Tensor, n_samples: int = 1000):
        samples = self.flow_distribution(inputs).sample((n_samples,)).transpose(0, 1)
        return self.model.head.to_theta(samples), inputs.new_ones(len(inputs))

    @torch.no_grad()
    def log_prob(self, theta: torch.Tensor, inputs: torch.Tensor, z_box=None):
        head = self.model.head
        u = head.to_u(theta)
        phi_log = -0.5 * (math.log(2 * math.pi) + u.square())
        density = self.flow_distribution(inputs).log_prob(u) - head.log_span_sum - phi_log.sum(dim=-1)
        in_box = ((theta >= head.low) & (theta <= head.high)).all(dim=-1)
        return torch.where(in_box, density, -torch.inf)
