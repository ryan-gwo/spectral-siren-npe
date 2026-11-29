"""Permutation-invariant DeepSets & Set Transformer NPE architectures."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import zuko


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class BoxPriorNSFHead(nn.Module):
    """Conditional Zuko Neural Spline Flow operating on linearly normalized [-1, 1]^D prior box."""

    def __init__(
        self,
        theta_dim: int,
        context_dim: int,
        low: np.ndarray,
        high: np.ndarray,
        transforms: int = 5,
        bins: int = 8,
        hidden_features: Tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        self.theta_dim = int(theta_dim)
        self.context_dim = int(context_dim)
        self.register_buffer("low", torch.as_tensor(low, dtype=torch.float32))
        self.register_buffer("high", torch.as_tensor(high, dtype=torch.float32))
        self.register_buffer(
            "half_span", 0.5 * (self.high - self.low)
        )
        self.register_buffer(
            "log_jac_u_to_theta",
            torch.sum(torch.log(0.5 * (self.high - self.low))),
        )
        self.flow = zuko.flows.NSF(
            features=self.theta_dim,
            context=self.context_dim,
            transforms=int(transforms),
            bins=int(bins),
            hidden_features=hidden_features,
        )

    def to_u(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta - self.low) / self.half_span - 1.0

    def to_theta(self, u: torch.Tensor) -> torch.Tensor:
        return self.low + self.half_span * (u + 1.0)

    def loss(self, theta: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        u = self.to_u(theta)
        return -self.flow(context).log_prob(u).mean()

    @torch.no_grad()
    def estimate_z_box(self, context: torch.Tensor, n_mc: int = 4096) -> torch.Tensor:
        """Estimate box normalization constant P(u in [-1, 1]^D | context)."""
        dist = self.flow(context)
        u_mc = dist.sample((int(n_mc),))  # (M, B, D)
        in_box = torch.all((u_mc >= -1.0) & (u_mc <= 1.0), dim=-1)
        return in_box.float().mean(dim=0).clamp(min=1e-4)

    @torch.no_grad()
    def sample_box(
        self,
        context: torch.Tensor,
        n_samples: int,
        n_z_mc: int = 4096,
        max_rounds: int = 40,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw exact prior-box-truncated posterior samples of shape (B, n_samples, D)."""
        bsz = context.shape[0]
        dist = self.flow(context)
        z_box = self.estimate_z_box(context, n_mc=n_z_mc)

        out = torch.empty(
            (bsz, int(n_samples), self.theta_dim),
            dtype=context.dtype,
            device=context.device,
        )
        filled = torch.zeros(bsz, dtype=torch.long, device=context.device)
        batch_draw = max(int(n_samples * 1.4), 512)

        for _ in range(max_rounds):
            if torch.all(filled >= n_samples):
                break
            u_cand = dist.sample((batch_draw,))  # (L, B, D)
            in_box = torch.all((u_cand >= -1.0) & (u_cand <= 1.0), dim=-1)
            for b in range(bsz):
                need = int(n_samples - filled[b].item())
                if need <= 0:
                    continue
                ok = u_cand[:, b, :][in_box[:, b]]
                if ok.shape[0] > 0:
                    take = min(ok.shape[0], need)
                    start = int(filled[b].item())
                    out[b, start : start + take] = self.to_theta(ok[:take])
                    filled[b] += take

        if not torch.all(filled >= n_samples):
            # Fallback clamping only if flow mass inside box was catastrophically small
            for b in range(bsz):
                need = int(n_samples - filled[b].item())
                if need > 0:
                    u_fb = torch.clamp(dist.sample((need,))[:, b, :], -1.0, 1.0)
                    start = int(filled[b].item())
                    out[b, start:] = self.to_theta(u_fb)
        return out, z_box

    @torch.no_grad()
    def log_prob_box(
        self,
        theta: torch.Tensor,
        context: torch.Tensor,
        z_box: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> torch.Tensor:
        """Evaluate box-truncated physical log posterior density log q(theta | D).

        Supports theta of shape (B, D) or (M, B, D) against context of shape (B, C).
        """
        if z_box is None:
            z_box = self.estimate_z_box(context, n_mc=n_z_mc)
        u = self.to_u(theta)
        in_box = torch.all((u >= -1.0) & (u <= 1.0), dim=-1)
        lp_u = self.flow(context).log_prob(u)
        log_z = torch.log(z_box)
        if lp_u.ndim == 2 and log_z.ndim == 1:
            log_z = log_z.unsqueeze(0)
        lp_phys = lp_u - self.log_jac_u_to_theta - log_z
        return torch.where(in_box, lp_phys, torch.full_like(lp_phys, float("-inf")))


class DeepSetsEncoder(nn.Module):
    """Mask-aware permutation-invariant DeepSets encoder (mean + std + ln N)."""

    def __init__(
        self,
        in_dim: int = 4,
        hidden_dim: int = 128,
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            ResidualMLPBlock(hidden_dim),
            ResidualMLPBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.phi(x)  # (B, N, H)
        if mask is None:
            n_val = torch.full(
                (x.shape[0], 1),
                float(x.shape[1]),
                dtype=x.dtype,
                device=x.device,
            )
            mean_h = h.mean(dim=1)
            var_h = h.var(dim=1, unbiased=False)
        else:
            m = mask.to(dtype=h.dtype).unsqueeze(-1)  # (B, N, 1)
            n_val = m.sum(dim=1).clamp(min=1.0)  # (B, 1)
            mean_h = (h * m).sum(dim=1) / n_val
            diff = (h - mean_h.unsqueeze(1)) * m
            var_h = (diff * diff).sum(dim=1) / n_val
        std_h = torch.sqrt(var_h + 1e-6)
        ln_n = torch.log(n_val)
        return self.rho(torch.cat([mean_h, std_h, ln_n], dim=-1))


class DeepSetsNPE(nn.Module):
    """Model 2a: Permutation-Invariant DeepSets + Conditional Neural Spline Flow."""

    def __init__(
        self,
        low: np.ndarray,
        high: np.ndarray,
        in_dim: int = 4,
        hidden_dim: int = 128,
        cond_dim: int = 128,
        transforms: int = 5,
        bins: int = 8,
        flow_hidden: Tuple[int, ...] = (128, 128),
        x_mean: Optional[np.ndarray] = None,
        x_std: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        mean_init = np.zeros(in_dim, dtype=np.float32) if x_mean is None else np.asarray(x_mean, dtype=np.float32)
        std_init = np.ones(in_dim, dtype=np.float32) if x_std is None else np.asarray(x_std, dtype=np.float32)
        self.register_buffer("x_mean", torch.as_tensor(mean_init, dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(np.maximum(std_init, 1e-6), dtype=torch.float32))

        self.encoder = DeepSetsEncoder(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=cond_dim)
        self.head = BoxPriorNSFHead(
            theta_dim=len(low),
            context_dim=cond_dim,
            low=low,
            high=high,
            transforms=transforms,
            bins=bins,
            hidden_features=flow_hidden,
        )

    def normalize_events(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def encode(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.encoder(self.normalize_events(x), mask=mask)

    def loss(
        self, theta: torch.Tensor, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        ctx = self.encode(x, mask=mask)
        return self.head.loss(theta, ctx)

    @torch.no_grad()
    def sample_posterior(
        self,
        x: torch.Tensor,
        n_samples: int = 1000,
        mask: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = self.encode(x, mask=mask)
        return self.head.sample_box(ctx, n_samples=n_samples, n_z_mc=n_z_mc)

    @torch.no_grad()
    def log_prob(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        z_box: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> torch.Tensor:
        ctx = self.encode(x, mask=mask)
        return self.head.log_prob_box(theta, ctx, z_box=z_box, n_z_mc=n_z_mc)
