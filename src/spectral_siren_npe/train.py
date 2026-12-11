"""Unified PyTorch NPE training harness (AdamW, warmup+cosine LR, event permutation)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class NPETrainConfig:
    epochs: int = 90
    batch_size: int = 256
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    warmup_epochs: int = 3
    patience: int = 18
    device: str = "cpu"
    seed: int = 42


def train_npe_model(
    model: nn.Module,
    train_inputs: np.ndarray,
    train_theta: np.ndarray,
    val_inputs: np.ndarray,
    val_theta: np.ndarray,
    cfg: NPETrainConfig,
    checkpoint_path: str | Path,
    permute_events: bool = False,
) -> Dict[str, Any]:
    """Train NPE model via amortized negative log-likelihood with best-val checkpointing."""
    torch.manual_seed(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)
    model = model.to(dev)

    x_tr = torch.as_tensor(train_inputs, dtype=torch.float32)
    th_tr = torch.as_tensor(train_theta, dtype=torch.float32)
    x_va = torch.as_tensor(val_inputs, dtype=torch.float32)
    th_va = torch.as_tensor(val_theta, dtype=torch.float32)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    def _lr_lambda(epoch: int) -> float:
        if epoch < cfg.warmup_epochs:
            return float(epoch + 1) / float(max(cfg.warmup_epochs, 1))
        progress = float(epoch - cfg.warmup_epochs) / float(
            max(cfg.epochs - cfg.warmup_epochs, 1)
        )
        cos_val = 0.5 * (1.0 + np.cos(np.pi * progress))
        min_ratio = cfg.min_lr / cfg.lr
        return float(min_ratio + (1.0 - min_ratio) * cos_val)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    n_tr = x_tr.shape[0]
    n_va = x_va.shape[0]
    bs = int(cfg.batch_size)
    best_val = float("inf")
    best_epoch = -1
    no_improve = 0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "lr": []}

    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_tr)
        tr_sum = 0.0
        n_batches = 0
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            xb = x_tr[idx].to(dev)
            tb = th_tr[idx].to(dev)
            if permute_events and xb.ndim == 3:
                ev_perm = torch.as_tensor(
                    np_rng.permutation(xb.shape[1]), dtype=torch.long, device=dev
                )
                xb = xb[:, ev_perm, :]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(tb, xb)
            loss.backward()
            if cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            tr_sum += float(loss.item()) * xb.shape[0]
            n_batches += xb.shape[0]

        scheduler.step()
        train_loss = tr_sum / max(n_batches, 1)

        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for start in range(0, n_va, bs):
                xb = x_va[start : start + bs].to(dev)
                tb = th_va[start : start + bs].to(dev)
                va_sum += float(model.loss(tb, xb).item()) * xb.shape[0]
        val_loss = va_sum / max(n_va, 1)

        cur_lr = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(cur_lr)

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0 or epoch == 0 or no_improve == 0:
            print(
                f"  Epoch {epoch+1:3d}/{cfg.epochs} | lr={cur_lr:.2e} "
                f"| train={train_loss:.4f} | val={val_loss:.4f} (best={best_val:.4f})",
                flush=True,
            )

        if no_improve >= cfg.patience:
            print(f"  Early stopping at epoch {epoch+1} (best epoch {best_epoch+1})", flush=True)
            break

    if dev.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu()

    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(cfg),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "elapsed_sec": elapsed,
            "history": history,
        },
        ckpt,
    )
    log_path = ckpt.with_suffix(".history.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "elapsed_sec": elapsed,
                "n_params": int(sum(p.numel() for p in model.parameters())),
                "history": history,
            },
            f,
            indent=2,
        )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "elapsed_sec": elapsed,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "checkpoint_path": str(ckpt),
    }
