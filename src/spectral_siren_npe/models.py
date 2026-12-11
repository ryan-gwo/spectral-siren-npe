"""Permutation-invariant DeepSets & Set Transformer NPE architectures."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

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
    """Conditional Zuko Neural Spline Flow over a bounded box prior.

    Supports:
    - ``transform_mode='linear'``: [-1, 1]^D linear scaling with exact MC box truncation
      (Phase 2 default; best for low-dimensional Stage A checkpoints).
    - ``transform_mode='probit'``: Exact Probit bijection u = sqrt(2)*erfinv(2*v - 1) onto R^D
      matched to Zuko's DiagNormal(0, I) base, guaranteeing z_box == 1.0 and zero rejected draws
      across high-dimensional Stage B/B'/C/D parameter spaces (MPS-compatible).
    """

    def __init__(
        self,
        theta_dim: int,
        context_dim: int,
        low: np.ndarray,
        high: np.ndarray,
        transforms: int = 5,
        bins: int = 8,
        hidden_features: Tuple[int, ...] = (128, 128),
        transform_mode: str = "linear",
    ) -> None:
        super().__init__()
        if transform_mode not in {"linear", "probit"}:
            raise ValueError(f"Unsupported transform_mode: {transform_mode}")
        self.theta_dim = int(theta_dim)
        self.context_dim = int(context_dim)
        self.transform_mode = str(transform_mode)
        self._probit_eps = 1e-5
        self.register_buffer("low", torch.as_tensor(low, dtype=torch.float32))
        self.register_buffer("high", torch.as_tensor(high, dtype=torch.float32))
        self.register_buffer("span", self.high - self.low)
        self.register_buffer("half_span", 0.5 * self.span)
        self.register_buffer("log_span_sum", torch.sum(torch.log(self.span)))
        self.register_buffer("log_jac_u_to_theta", torch.sum(torch.log(self.half_span)))
        self.flow = zuko.flows.NSF(
            features=self.theta_dim,
            context=self.context_dim,
            transforms=int(transforms),
            bins=int(bins),
            hidden_features=hidden_features,
        )

    def to_u(self, theta: torch.Tensor) -> torch.Tensor:
        if self.transform_mode == "linear":
            return (theta - self.low) / self.half_span - 1.0
        v = ((theta - self.low) / self.span).clamp(self._probit_eps, 1.0 - self._probit_eps)
        return math.sqrt(2.0) * torch.erfinv(2.0 * v - 1.0)

    def to_theta(self, u: torch.Tensor) -> torch.Tensor:
        if self.transform_mode == "linear":
            return self.low + self.half_span * (u + 1.0)
        v = 0.5 * (1.0 + torch.erf(u / math.sqrt(2.0)))
        return torch.clamp(self.low + self.span * v, self.low, self.high)

    def loss(self, theta: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        u = self.to_u(theta)
        return -self.flow(context).log_prob(u).mean()

    @torch.no_grad()
    def estimate_z_box(self, context: torch.Tensor, n_mc: int = 4096) -> torch.Tensor:
        """Estimate box normalization constant P(theta in [low, high]^D | context)."""
        if self.transform_mode == "probit":
            return torch.ones(context.shape[0], dtype=context.dtype, device=context.device)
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
        """Draw exact prior-box posterior samples of shape (B, n_samples, D)."""
        bsz = context.shape[0]
        dist = self.flow(context)
        if self.transform_mode == "probit":
            z_box = torch.ones(bsz, dtype=context.dtype, device=context.device)
            u = dist.sample((int(n_samples),)).transpose(0, 1)  # (B, n_samples, D)
            return self.to_theta(u), z_box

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
        if self.transform_mode == "probit":
            in_box = torch.all((theta >= self.low) & (theta <= self.high), dim=-1)
            u = self.to_u(theta)
            lp_u = self.flow(context).log_prob(u)
            log_phi_u = -0.5 * math.log(2.0 * math.pi) - 0.5 * (u * u)
            lp_phys = lp_u - self.log_span_sum - torch.sum(log_phi_u, dim=-1)
            return torch.where(in_box, lp_phys, torch.full_like(lp_phys, float("-inf")))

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
        transform_mode: str = "linear",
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
            transform_mode=transform_mode,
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


class DeepSetsNPEEnsemble(nn.Module):
    """Equal-weight mixture of independently trained DeepSets+NSF models."""

    def __init__(self, models: Sequence[DeepSetsNPE]) -> None:
        super().__init__()
        if not models:
            raise ValueError("DeepSetsNPEEnsemble requires at least one component")
        self.models = nn.ModuleList(models)

    def loss(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.stack([model.loss(theta, x, mask=mask) for model in self.models]).mean()

    @torch.no_grad()
    def sample_posterior(
        self,
        x: torch.Tensor,
        n_samples: int = 1000,
        mask: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_components = len(self.models)
        base = int(n_samples) // n_components
        remainder = int(n_samples) - base * n_components
        samples = []
        z_boxes = []
        for idx, model in enumerate(self.models):
            n_draw = base + (1 if idx < remainder else 0)
            if n_draw <= 0:
                continue
            sample, z_box = model.sample_posterior(
                x, n_samples=n_draw, mask=mask, n_z_mc=n_z_mc
            )
            samples.append(sample)
            z_boxes.append(z_box)
        if not samples:
            raise ValueError("n_samples must be positive")
        return torch.cat(samples, dim=1), torch.stack(z_boxes).mean(dim=0)

    @torch.no_grad()
    def log_prob(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        z_box: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> torch.Tensor:
        component_log_probs = [
            model.log_prob(theta, x, mask=mask, z_box=z_box, n_z_mc=n_z_mc)
            for model in self.models
        ]
        return torch.logsumexp(torch.stack(component_log_probs, dim=0), dim=0) - np.log(
            len(self.models)
        )


class MultiheadAttentionBlock(nn.Module):
    """Pre-LN Multihead Attention Block (MAB) for Set Transformer."""

    def __init__(
        self, d_model: int, n_heads: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_k = nn.LayerNorm(d_model)
        # Keep dropout=0 inside nn.MultiheadAttention because PyTorch MPS SDPA
        # does not support attention dropout; apply dropout on the residual output.
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=int(n_heads),
            dropout=0.0,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qn = self.ln_q(q)
        kn = self.ln_k(k)
        attn_out, _ = self.attn(
            qn, kn, kn, key_padding_mask=key_padding_mask, need_weights=False
        )
        h = q + self.drop_attn(attn_out)
        return h + self.ff(self.ln_ff(h))


class InducedSetAttentionBlock(nn.Module):
    """Induced Set Attention Block (ISAB_m, Lee et al. 2019) with mask invariance."""

    def __init__(
        self,
        d_model: int,
        n_inducing: int = 16,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, int(n_inducing), d_model) * 0.02)
        self.mab1 = MultiheadAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
        self.mab2 = MultiheadAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        bsz = x.shape[0]
        kpm = (~mask.bool()) if mask is not None else None
        h = self.mab1(self.inducing.expand(bsz, -1, -1), x, key_padding_mask=kpm)
        y = self.mab2(x, h, key_padding_mask=None)
        if mask is not None:
            y = y * mask.to(dtype=y.dtype).unsqueeze(-1)
        return y


class SetTransformerEncoder(nn.Module):
    """Mask-aware Permutation-Invariant Set Transformer Encoder (ISAB + PMA + ln N)."""

    def __init__(
        self,
        in_dim: int = 4,
        d_model: int = 96,
        n_heads: int = 4,
        n_inducing: int = 16,
        n_seeds: int = 4,
        n_isab: int = 2,
        out_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.isabs = nn.ModuleList(
            [
                InducedSetAttentionBlock(
                    d_model=d_model,
                    n_inducing=n_inducing,
                    n_heads=n_heads,
                    dropout=dropout,
                )
                for _ in range(int(n_isab))
            ]
        )
        self.seed_vectors = nn.Parameter(torch.randn(1, int(n_seeds), d_model) * 0.02)
        self.pma = MultiheadAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(int(n_seeds) * d_model + 1),
            nn.Linear(int(n_seeds) * d_model + 1, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is not None:
            m = mask.to(dtype=x.dtype).unsqueeze(-1)
            x = x * m
            n_val = m.sum(dim=1).clamp(min=1.0).squeeze(-1)  # (B,)
            kpm = ~mask.bool()
        else:
            m = None
            n_val = torch.full(
                (x.shape[0],), float(x.shape[1]), dtype=x.dtype, device=x.device
            )
            kpm = None

        h = self.input_mlp(x)
        if m is not None:
            h = h * m
        for layer in self.isabs:
            h = layer(h, mask=mask)

        p = self.pma(
            self.seed_vectors.expand(x.shape[0], -1, -1), h, key_padding_mask=kpm
        )
        ln_n = torch.log(n_val).unsqueeze(-1)
        feat = torch.cat([p.reshape(x.shape[0], -1), ln_n], dim=-1)
        return self.out_proj(feat)


class SetTransformerNPE(nn.Module):
    """Model 2b: Permutation-Invariant Set Transformer + Conditional Neural Spline Flow."""

    def __init__(
        self,
        low: np.ndarray,
        high: np.ndarray,
        in_dim: int = 4,
        d_model: int = 96,
        n_heads: int = 4,
        n_inducing: int = 16,
        n_seeds: int = 4,
        n_isab: int = 2,
        cond_dim: int = 128,
        dropout: float = 0.05,
        transforms: int = 5,
        bins: int = 8,
        flow_hidden: Tuple[int, ...] = (128, 128),
        x_mean: Optional[np.ndarray] = None,
        x_std: Optional[np.ndarray] = None,
        transform_mode: str = "linear",
    ) -> None:
        super().__init__()
        mean_init = (
            np.zeros(in_dim, dtype=np.float32)
            if x_mean is None
            else np.asarray(x_mean, dtype=np.float32)
        )
        std_init = (
            np.ones(in_dim, dtype=np.float32)
            if x_std is None
            else np.asarray(x_std, dtype=np.float32)
        )
        self.register_buffer("x_mean", torch.as_tensor(mean_init, dtype=torch.float32))
        self.register_buffer(
            "x_std", torch.as_tensor(np.maximum(std_init, 1e-6), dtype=torch.float32)
        )

        self.encoder = SetTransformerEncoder(
            in_dim=in_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_inducing=n_inducing,
            n_seeds=n_seeds,
            n_isab=n_isab,
            out_dim=cond_dim,
            dropout=dropout,
        )
        self.head = BoxPriorNSFHead(
            theta_dim=len(low),
            context_dim=cond_dim,
            low=low,
            high=high,
            transforms=transforms,
            bins=bins,
            hidden_features=flow_hidden,
            transform_mode=transform_mode,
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


class SetTransformerNPEEnsemble(nn.Module):
    """Equal-weight mixture of independently trained Set Transformer+NSF models."""

    def __init__(self, models: Sequence[SetTransformerNPE]) -> None:
        super().__init__()
        if not models:
            raise ValueError("SetTransformerNPEEnsemble requires at least one component")
        self.models = nn.ModuleList(models)

    def loss(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.stack([model.loss(theta, x, mask=mask) for model in self.models]).mean()

    @torch.no_grad()
    def sample_posterior(
        self,
        x: torch.Tensor,
        n_samples: int = 1000,
        mask: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_components = len(self.models)
        base = int(n_samples) // n_components
        remainder = int(n_samples) - base * n_components
        samples = []
        z_boxes = []
        for idx, model in enumerate(self.models):
            n_draw = base + (1 if idx < remainder else 0)
            if n_draw <= 0:
                continue
            sample, z_box = model.sample_posterior(
                x, n_samples=n_draw, mask=mask, n_z_mc=n_z_mc
            )
            samples.append(sample)
            z_boxes.append(z_box)
        if not samples:
            raise ValueError("n_samples must be positive")
        return torch.cat(samples, dim=1), torch.stack(z_boxes).mean(dim=0)

    @torch.no_grad()
    def log_prob(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        z_box: Optional[torch.Tensor] = None,
        n_z_mc: int = 4096,
    ) -> torch.Tensor:
        component_log_probs = [
            model.log_prob(theta, x, mask=mask, z_box=z_box, n_z_mc=n_z_mc)
            for model in self.models
        ]
        return torch.logsumexp(torch.stack(component_log_probs, dim=0), dim=0) - np.log(
            len(self.models)
        )
