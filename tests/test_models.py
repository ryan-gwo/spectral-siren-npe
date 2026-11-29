"""Unit tests for permutation invariance, box-normalized flows, and summary features."""

import numpy as np
import torch

from spectral_siren_npe.baselines import SummaryFlowNPE
from spectral_siren_npe.features import FeatureStandardizer, extract_catalog_features
from spectral_siren_npe.models import DeepSetsNPE


def test_deepsets_exact_permutation_invariance_and_masking():
    torch.manual_seed(0)
    low = np.array([40.0, 25.0], dtype=np.float32)
    high = np.array([120.0, 45.0], dtype=np.float32)
    model = DeepSetsNPE(low=low, high=high, hidden_dim=64, cond_dim=64, flow_hidden=(64, 64))
    model.eval()

    rng = np.random.default_rng(123)
    x = torch.from_numpy(rng.normal(size=(4, 50, 4)).astype(np.float32))
    perm = torch.from_numpy(rng.permutation(50))

    with torch.no_grad():
        c1 = model.encode(x)
        c2 = model.encode(x[:, perm, :])
        diff = torch.max(torch.abs(c1 - c2)).item()
        assert diff < 1e-5, f"DeepSets permutation error={diff}"

        # Masked variable length test: trailing padded elements must not affect output
        mask = torch.ones((4, 50), dtype=torch.bool)
        mask[:, 32:] = False
        x_pad = x.clone()
        x_pad[:, 32:, :] = 9999.0
        c_mask1 = model.encode(x, mask=mask)
        c_mask2 = model.encode(x_pad, mask=mask)
        diff_mask = torch.max(torch.abs(c_mask1 - c_mask2)).item()
        assert diff_mask < 1e-5, f"Masked invariance error={diff_mask}"


def test_summary_features_permutation_invariance_and_standardizer():
    rng = np.random.default_rng(77)
    x = rng.normal(loc=[3.5, 0.7, 7.5, 0.25], scale=[0.4, 0.15, 0.6, 0.05], size=(8, 120, 4))
    x[:, :, 1] = np.clip(x[:, :, 1], 0.1, 1.0)
    x[:, :, 3] = np.clip(x[:, :, 3], 0.16, 0.44)
    f1 = extract_catalog_features(x)
    perm = rng.permutation(120)
    f2 = extract_catalog_features(x[:, perm, :])
    assert np.all(np.isfinite(f1))
    assert f1.ndim == 2 and f1.shape[0] == 8
    max_diff = float(np.max(np.abs(f1 - f2)))
    assert max_diff < 1e-5, f"Summary features permutation error={max_diff}"

    std = FeatureStandardizer().fit(f1)
    ft = std.transform(f1)
    assert np.all(np.isfinite(ft))


def test_box_normalized_flow_integral_and_bounds():
    torch.manual_seed(9)
    low = np.array([40.0, 25.0], dtype=np.float32)
    high = np.array([120.0, 45.0], dtype=np.float32)
    model = DeepSetsNPE(low=low, high=high, hidden_dim=64, cond_dim=64, flow_hidden=(64, 64))
    model.eval()

    x = torch.randn((2, 40, 4), dtype=torch.float32)
    samples, z_box = model.sample_posterior(x, n_samples=500, n_z_mc=4096)
    assert samples.shape == (2, 500, 2)
    assert torch.all(samples[:, :, 0] >= 40.0) and torch.all(samples[:, :, 0] <= 120.0)
    assert torch.all(samples[:, :, 1] >= 25.0) and torch.all(samples[:, :, 1] <= 45.0)

    # Verify log_prob integrates over the 2D box to ~ 1.0 and supports (M, B, D) broadcasting
    h_g = np.linspace(40.0, 120.0, 61)
    m_g = np.linspace(25.0, 45.0, 61)
    HH, MM = np.meshgrid(h_g, m_g, indexing="ij")
    pts = np.stack([HH.ravel(), MM.ravel()], axis=-1).astype(np.float32)  # (3721, 2)
    pts_b = torch.from_numpy(pts)[:, None, :].expand(-1, 2, -1)  # (M, B, 2)
    lp = model.log_prob(pts_b, x, z_box=z_box)
    assert lp.shape == (3721, 2)
    pdf0 = np.exp(lp[:, 0].numpy()).reshape(61, 61)
    integral0 = float(np.trapezoid(np.trapezoid(pdf0, m_g, axis=1), h_g))
    assert abs(integral0 - 1.0) < 0.03, f"Box integral={integral0}"

    # Outside box must return -inf
    out_pt = torch.tensor([[10.0, 35.0], [70.0, 50.0]], dtype=torch.float32)
    lp_out = model.log_prob(out_pt, x, z_box=z_box)
    assert torch.all(torch.isneginf(lp_out))

    # SummaryFlowNPE smoke test
    s_model = SummaryFlowNPE(feat_dim=20, low=low, high=high)
    f_dummy = torch.randn((2, 20), dtype=torch.float32)
    loss_val = s_model.loss(torch.tensor([[70.0, 35.0], [80.0, 32.0]]), f_dummy)
    assert torch.isfinite(loss_val)
