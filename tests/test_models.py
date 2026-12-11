"""Unit tests for permutation invariance, box-normalized flows, and summary features."""

import numpy as np
import torch

from spectral_siren_npe.baselines import SummaryFlowNPE
from spectral_siren_npe.calibration import marginal_h0_kl_info_gain
from spectral_siren_npe.features import FeatureStandardizer, extract_catalog_features
from spectral_siren_npe.models import DeepSetsNPE, SetTransformerNPE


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


def test_set_transformer_exact_permutation_invariance_and_masking():
    torch.manual_seed(0)
    low = np.array([40.0, 25.0, 1.5, 0.0], dtype=np.float32)
    high = np.array([120.0, 45.0, 5.0, 5.0], dtype=np.float32)
    model = SetTransformerNPE(
        low=low, high=high, d_model=64, n_heads=4, n_inducing=12, n_seeds=4, cond_dim=64, flow_hidden=(64, 64)
    )
    model.eval()

    rng = np.random.default_rng(456)
    x = torch.from_numpy(rng.normal(size=(4, 50, 4)).astype(np.float32))
    perm = torch.from_numpy(rng.permutation(50))

    with torch.no_grad():
        c1 = model.encode(x)
        c2 = model.encode(x[:, perm, :])
        diff = torch.max(torch.abs(c1 - c2)).item()
        assert diff < 1e-5, f"SetTransformer permutation error={diff}"

        mask = torch.ones((4, 50), dtype=torch.bool)
        mask[:, 30:] = False
        x_pad = x.clone()
        x_pad[:, 30:, :] = 9999.0
        c_mask1 = model.encode(x, mask=mask)
        c_mask2 = model.encode(x_pad, mask=mask)
        diff_mask = torch.max(torch.abs(c_mask1 - c_mask2)).item()
        assert diff_mask < 1e-5, f"SetTransformer masked invariance error={diff_mask}"


def test_probit_box_nsf_exact_normalization_and_identity():
    torch.manual_seed(17)
    # 2D normalization integral test
    low2 = np.array([40.0, 25.0], dtype=np.float32)
    high2 = np.array([120.0, 45.0], dtype=np.float32)
    m2 = DeepSetsNPE(
        low=low2, high=high2, hidden_dim=64, cond_dim=64, flow_hidden=(64, 64), transform_mode="probit"
    )
    m2.eval()
    x = torch.randn((2, 40, 4), dtype=torch.float32)
    s2, zb2 = m2.sample_posterior(x, n_samples=500)
    assert torch.allclose(zb2, torch.ones_like(zb2))
    assert torch.all(s2[:, :, 0] >= 40.0) and torch.all(s2[:, :, 0] <= 120.0)
    assert torch.all(s2[:, :, 1] >= 25.0) and torch.all(s2[:, :, 1] <= 45.0)

    h_g = np.linspace(40.0, 120.0, 61)
    m_g = np.linspace(25.0, 45.0, 61)
    HH, MM = np.meshgrid(h_g, m_g, indexing="ij")
    pts = np.stack([HH.ravel(), MM.ravel()], axis=-1).astype(np.float32)
    pts_b = torch.from_numpy(pts)[:, None, :].expand(-1, 2, -1)
    lp = m2.log_prob(pts_b, x, z_box=zb2)
    pdf0 = np.exp(lp[:, 0].numpy()).reshape(61, 61)
    integral0 = float(np.trapezoid(np.trapezoid(pdf0, m_g, axis=1), h_g))
    assert abs(integral0 - 1.0) < 0.02, f"Probit 2D integral={integral0}"

    out_pt = torch.tensor([[10.0, 35.0], [70.0, 50.0]], dtype=torch.float32)
    assert torch.all(torch.isneginf(m2.log_prob(out_pt, x, z_box=zb2)))

    # 10D probit & MPS compatibility smoke test
    low10 = np.linspace(0.0, 5.0, 10, dtype=np.float32)
    high10 = low10 + 10.0
    m10 = SetTransformerNPE(
        low=low10, high=high10, d_model=64, n_heads=4, n_inducing=8, n_seeds=4,
        cond_dim=64, transforms=4, flow_hidden=(64, 64), transform_mode="probit"
    )
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        m10 = m10.to(dev)
        x10 = torch.randn((4, 30, 4), device=dev)
        th10 = torch.from_numpy(np.random.default_rng(1).uniform(low10, high10, size=(4, 10)).astype(np.float32)).to(dev)
        loss = m10.loss(th10, x10)
        loss.backward()
        torch.mps.synchronize()
        m10.eval()
        s10, zb10 = m10.sample_posterior(x10, n_samples=200)
        lp10 = m10.log_prob(th10, x10, z_box=zb10)
        torch.mps.synchronize()
        assert torch.isfinite(loss) and torch.all(torch.isfinite(s10)) and torch.all(torch.isfinite(lp10))


def test_marginal_h0_kl_info_gain_accuracy():
    rng = np.random.default_rng(31415)
    # Uniform(40, 120) -> exact KL = 0
    s_uni = rng.uniform(40.0, 120.0, size=5000)
    kl_uni = float(marginal_h0_kl_info_gain(s_uni, 40.0, 120.0))
    assert kl_uni < 0.025, f"Uniform KL={kl_uni}"

    # N(70, 8^2) inside [40, 120] -> exact KL = log(80 / (sqrt(2*pi*e)*8)) = log(10 / sqrt(2*pi*e)) = 0.8845 nats
    s_norm = np.clip(rng.normal(70.0, 8.0, size=5000), 40.0, 120.0)
    kl_norm = float(marginal_h0_kl_info_gain(s_norm, 40.0, 120.0))
    exact = float(np.log(80.0 / (np.sqrt(2.0 * np.pi * np.e) * 8.0)))
    assert abs(kl_norm - exact) < 0.03, f"Gaussian KL={kl_norm:.4f} vs exact={exact:.4f}"
