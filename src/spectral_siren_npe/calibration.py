"""SBC rank diagnostics, Clopper-Pearson binomial CIs, TARP, ELPD, KL gain, and HBI comparison."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import chisquare, kstest, wasserstein_distance


def binomial_ci_clopper_pearson(
    k: int, n: int, alpha: float = 0.05
) -> Tuple[float, float]:
    """Exact two-sided 1-alpha Clopper-Pearson binomial confidence interval."""
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def run_sbc_and_coverage(
    sample_fn: Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray]],
    log_prob_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    test_inputs: np.ndarray,
    test_theta: np.ndarray,
    param_names: Sequence[str],
    low: np.ndarray,
    high: np.ndarray,
    n_post_samples: int = 1000,
    batch_size: int = 64,
    n_rank_bins: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full calibration & information evaluation on M independent holdout catalogs.

    Parameters
    ----------
    sample_fn(inputs_batch, n_samples) -> (samples (B, L, D), z_box (B,))
    log_prob_fn(theta_query (B, D) or (L_kl, B, D), inputs_batch, z_box) -> log_prob
    """
    rng = np.random.default_rng(seed)
    m_cat = int(test_theta.shape[0])
    d_dim = int(test_theta.shape[1])
    prior_log_vol = float(np.sum(np.log(high - low)))

    all_samples = np.empty((m_cat, n_post_samples, d_dim), dtype=np.float64)
    z_boxes = np.empty(m_cat, dtype=np.float64)
    elpd_vals = np.empty(m_cat, dtype=np.float64)
    kl_vals = np.empty(m_cat, dtype=np.float64)

    for start in range(0, m_cat, batch_size):
        end = min(start + batch_size, m_cat)
        xb = test_inputs[start:end]
        tb = test_theta[start:end]
        s_b, zb = sample_fn(xb, n_post_samples)
        all_samples[start:end] = s_b
        z_boxes[start:end] = zb
        elpd_vals[start:end] = log_prob_fn(tb, xb, zb)
        # Expected KL info gain: log(V_prior) + E_{theta ~ q}[log q(theta | x)]
        s_kl = np.transpose(s_b[:, :256, :], (1, 0, 2))  # (256, B, D)
        lp_s = log_prob_fn(s_kl, xb, zb)  # (256, B)
        kl_vals[start:end] = prior_log_vol + np.mean(lp_s, axis=0)

    # 1. Per-parameter SBC ranks + uniformity tests
    ranks: Dict[str, np.ndarray] = {}
    sbc_stats: Dict[str, Any] = {}
    for j, name in enumerate(param_names):
        r = np.sum(all_samples[:, :, j] < test_theta[:, j : j + 1], axis=1)
        ranks[name] = r
        u_ranks = (r + rng.uniform(0.0, 1.0, size=m_cat)) / float(n_post_samples + 1)
        ks_res = kstest(u_ranks, "uniform")
        hist, _ = np.histogram(u_ranks, bins=np.linspace(0.0, 1.0, n_rank_bins + 1))
        chi_res = chisquare(hist, f_exp=np.full(n_rank_bins, m_cat / float(n_rank_bins)))
        sbc_stats[name] = {
            "ks_stat": float(ks_res.statistic),
            "ks_pvalue": float(ks_res.pvalue),
            "chi2_stat": float(chi_res.statistic),
            "chi2_pvalue": float(chi_res.pvalue),
            "hist_counts": hist.tolist(),
        }

    # 2. Marginal empirical coverage across curve & gate levels [0.50, 0.68, 0.90]
    curve_levels = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.68, 0.70, 0.80, 0.90, 0.95]
    gate_levels = [0.50, 0.68, 0.90]
    coverage: Dict[str, Any] = {}
    all_gates_pass = True

    for j, name in enumerate(param_names):
        curve = []
        gate_info = {}
        for lvl in curve_levels:
            lo_q = np.quantile(all_samples[:, :, j], 0.5 * (1.0 - lvl), axis=1)
            hi_q = np.quantile(all_samples[:, :, j], 0.5 * (1.0 + lvl), axis=1)
            hits = int(np.sum((test_theta[:, j] >= lo_q) & (test_theta[:, j] <= hi_q)))
            emp = hits / float(m_cat)
            ci_lo, ci_hi = binomial_ci_clopper_pearson(hits, m_cat, alpha=0.05)
            inside = bool(ci_lo <= lvl <= ci_hi)
            entry = {
                "nominal": float(lvl),
                "hits": hits,
                "empirical": float(emp),
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "nominal_in_ci95": inside,
            }
            curve.append(entry)
            if lvl in gate_levels:
                gate_info[f"{int(round(lvl*100))}%"] = entry
                if not inside:
                    all_gates_pass = False
        widths68 = np.quantile(all_samples[:, :, j], 0.84, axis=1) - np.quantile(
            all_samples[:, :, j], 0.16, axis=1
        )
        widths90 = np.quantile(all_samples[:, :, j], 0.95, axis=1) - np.quantile(
            all_samples[:, :, j], 0.05, axis=1
        )
        coverage[name] = {
            "curve": curve,
            "gates": gate_info,
            "width68_median": float(np.median(widths68)),
            "width68_mean": float(np.mean(widths68)),
            "width68_iqr": [
                float(np.quantile(widths68, 0.25)),
                float(np.quantile(widths68, 0.75)),
            ],
            "width90_median": float(np.median(widths90)),
        }

    # 3. Multivariate TARP coverage in normalized parameter space
    half_span = 0.5 * (high - low)
    u_true = (test_theta - low) / half_span - 1.0  # (M, D)
    u_samp = (all_samples - low) / half_span - 1.0  # (M, L, D)
    u_ref = rng.uniform(-1.5, 1.5, size=(m_cat, d_dim))
    d_true = np.linalg.norm(u_true - u_ref, axis=-1)  # (M,)
    d_samp = np.linalg.norm(u_samp - u_ref[:, None, :], axis=-1)  # (M, L)
    f_tarp = np.mean(d_samp < d_true[:, None], axis=1)
    tarp_curve = []
    tarp_gates = {}
    for lvl in curve_levels:
        hits = int(np.sum(f_tarp <= lvl))
        emp = hits / float(m_cat)
        ci_lo, ci_hi = binomial_ci_clopper_pearson(hits, m_cat, alpha=0.05)
        inside = bool(ci_lo <= lvl <= ci_hi)
        entry = {
            "nominal": float(lvl),
            "hits": hits,
            "empirical": float(emp),
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "nominal_in_ci95": inside,
        }
        tarp_curve.append(entry)
        if lvl in gate_levels:
            tarp_gates[f"{int(round(lvl*100))}%"] = entry
            if not inside:
                all_gates_pass = False

    finite_elpd = elpd_vals[np.isfinite(elpd_vals)]
    return {
        "m_catalogs": m_cat,
        "n_post_samples": int(n_post_samples),
        "all_coverage_gates_pass": bool(all_gates_pass),
        "sbc": sbc_stats,
        "ranks": {k: v.tolist() for k, v in ranks.items()},
        "marginal_coverage": coverage,
        "tarp": {"curve": tarp_curve, "gates": tarp_gates},
        "elpd_mean": float(np.mean(finite_elpd)) if finite_elpd.size > 0 else float("-inf"),
        "elpd_se": float(np.std(finite_elpd, ddof=1) / np.sqrt(len(finite_elpd))) if finite_elpd.size > 1 else 0.0,
        "elpd_finite_count": int(finite_elpd.size),
        "kl_info_gain_mean_nats": float(np.mean(kl_vals)),
        "kl_info_gain_se_nats": float(np.std(kl_vals, ddof=1) / np.sqrt(m_cat)),
        "mean_z_box": float(np.mean(z_boxes)),
        "min_z_box": float(np.min(z_boxes)),
    }


def compare_npe_vs_hbi_2d(
    hbi_results: Sequence[Mapping[str, Any]],
    npe_samples_list: Sequence[np.ndarray],
    npe_pdf_grid_list: Sequence[np.ndarray],
    seed: int = 123,
) -> Dict[str, Any]:
    """Compare NPE against exact 2D Grid HBI across representative test catalogs."""
    from spectral_siren_npe.hbi import GridHBI2D

    rng = np.random.default_rng(seed)
    w1_h0, w1_mu = [], []
    jsd_2d = []
    med_err_h0, med_err_mu = [], []
    w68_ratio_h0, w68_ratio_mu = [], []
    per_catalog = []

    for idx, (hbi_r, npe_s, npe_pdf) in enumerate(
        zip(hbi_results, npe_samples_list, npe_pdf_grid_list)
    ):
        H0_g = hbi_r["H0_grid"]
        mu_g = hbi_r["mu_grid"]
        hbi_pdf = hbi_r["post_pdf"]
        hbi_s = GridHBI2D.sample_posterior(hbi_r, n_samples=npe_s.shape[0], rng=rng)

        std_h0 = max(hbi_r["summary"]["H0"]["std"], 1e-6)
        std_mu = max(hbi_r["summary"]["mu_m"]["std"], 1e-6)
        d_w1_h0 = float(wasserstein_distance(hbi_s[:, 0], npe_s[:, 0]) / std_h0)
        d_w1_mu = float(wasserstein_distance(hbi_s[:, 1], npe_s[:, 1]) / std_mu)

        # 2D JSD on discrete normalized grid probabilities
        dH = float(H0_g[1] - H0_g[0])
        dM = float(mu_g[1] - mu_g[0])
        p = np.maximum(hbi_pdf * dH * dM, 0.0)
        p /= np.sum(p)
        q = np.maximum(npe_pdf * dH * dM, 0.0)
        q /= np.sum(q)
        m = 0.5 * (p + q)
        kl_pm = np.sum(np.where(p > 1e-15, p * np.log(p / np.maximum(m, 1e-15)), 0.0))
        kl_qm = np.sum(np.where(q > 1e-15, q * np.log(q / np.maximum(m, 1e-15)), 0.0))
        jsd = float(0.5 * (kl_pm + kl_qm))

        npe_med_h0 = float(np.median(npe_s[:, 0]))
        npe_med_mu = float(np.median(npe_s[:, 1]))
        npe_w68_h0 = float(np.quantile(npe_s[:, 0], 0.84) - np.quantile(npe_s[:, 0], 0.16))
        npe_w68_mu = float(np.quantile(npe_s[:, 1], 0.84) - np.quantile(npe_s[:, 1], 0.16))

        hbi_med_h0 = float(hbi_r["summary"]["H0"]["median"])
        hbi_med_mu = float(hbi_r["summary"]["mu_m"]["median"])
        hbi_w68_h0 = float(hbi_r["summary"]["H0"]["width68"])
        hbi_w68_mu = float(hbi_r["summary"]["mu_m"]["width68"])

        w1_h0.append(d_w1_h0)
        w1_mu.append(d_w1_mu)
        jsd_2d.append(jsd)
        med_err_h0.append(abs(npe_med_h0 - hbi_med_h0) / std_h0)
        med_err_mu.append(abs(npe_med_mu - hbi_med_mu) / std_mu)
        w68_ratio_h0.append(npe_w68_h0 / max(hbi_w68_h0, 1e-6))
        w68_ratio_mu.append(npe_w68_mu / max(hbi_w68_mu, 1e-6))

        per_catalog.append({
            "idx": idx,
            "hbi_H0_med": hbi_med_h0,
            "npe_H0_med": npe_med_h0,
            "hbi_H0_w68": hbi_w68_h0,
            "npe_H0_w68": npe_w68_h0,
            "hbi_mu_med": hbi_med_mu,
            "npe_mu_med": npe_med_mu,
            "hbi_mu_w68": hbi_w68_mu,
            "npe_mu_w68": npe_w68_mu,
            "w1_H0_sigma": d_w1_h0,
            "w1_mu_sigma": d_w1_mu,
            "jsd_2d_nats": jsd,
        })

    return {
        "n_catalogs": len(hbi_results),
        "mean_w1_H0_sigma": float(np.mean(w1_h0)),
        "max_w1_H0_sigma": float(np.max(w1_h0)),
        "mean_w1_mu_sigma": float(np.mean(w1_mu)),
        "max_w1_mu_sigma": float(np.max(w1_mu)),
        "mean_jsd_2d_nats": float(np.mean(jsd_2d)),
        "mean_med_err_H0_sigma": float(np.mean(med_err_h0)),
        "mean_med_err_mu_sigma": float(np.mean(med_err_mu)),
        "mean_w68_ratio_H0": float(np.mean(w68_ratio_h0)),
        "mean_w68_ratio_mu": float(np.mean(w68_ratio_mu)),
        "per_catalog": per_catalog,
    }
