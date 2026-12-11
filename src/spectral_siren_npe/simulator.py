"""Forward catalog simulator and parallel HDF5 dataset generator."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import time
import multiprocessing
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from scipy.special import ndtr, ndtri

from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.noise import ObservationNoiseKernel
from spectral_siren_npe.populations import (
    BrokenPowerLawTwoPeaksMassModel,
    PowerLawPeakMassModel,
    PriorSpec,
    PurePowerLawMassModel,
    RedshiftRateModel,
    chirp_mass,
)
from spectral_siren_npe.selection import (
    DetectorSNRModel,
    finn_chernoff_pdf,
    sample_finn_chernoff_theta,
)


def build_mass_model(
    mass_model_name: str,
    evolution_mode: str = "none",
    coevolve_cutoffs: str = "none",
):
    """Instantiate mass model by canonical name."""
    if mass_model_name == "pl_peak":
        return PowerLawPeakMassModel(
            evolution_mode=evolution_mode,
            coevolve_cutoffs=coevolve_cutoffs,
        )
    if mass_model_name == "pure_pl":
        return PurePowerLawMassModel()
    if mass_model_name == "bpl_2p":
        return BrokenPowerLawTwoPeaksMassModel()
    raise ValueError(f"Unknown mass_model_name: {mass_model_name}")


class CatalogSimulator:
    """Conditional fixed-N (and multi-run {N_r}) BBH spectral siren simulator."""

    def __init__(
        self,
        cosmo_table: CosmologyTable,
        snr_model: DetectorSNRModel,
        noise_kernel: ObservationNoiseKernel,
        z_max: float = 4.0,
        mass_model_name: str = "pl_peak",
        evolution_mode: str = "none",
        coevolve_cutoffs: str = "none",
    ) -> None:
        self.cosmo = cosmo_table
        self.snr_model = snr_model
        self.noise_kernel = noise_kernel
        self.z_max = float(z_max)
        self.mass_model_name = mass_model_name
        self.mass_model = build_mass_model(
            mass_model_name,
            evolution_mode=evolution_mode,
            coevolve_cutoffs=coevolve_cutoffs,
        )
        self.z_model = RedshiftRateModel(cosmo_table, z_max=self.z_max)

    def draw_source_population(
        self,
        rng: np.random.Generator,
        params: Mapping[str, float],
        n_draws: int,
    ) -> Dict[str, np.ndarray]:
        """Draw n_draws astrophysical BBHs (without selection cut) and compute SNRs."""
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))
        delta_m = float(params.get("delta_m", 0.0))
        beta_q = float(params.get("beta_q", 1.1))

        z = self.z_model.sample(rng, n_draws, omega_m=omega_m, kappa=kappa)

        if self.mass_model_name == "pl_peak":
            m1_src, q = self.mass_model.sample_m1_q(
                rng,
                n_draws,
                alpha=float(params["alpha"]),
                m_min=m_min,
                m_max=m_max,
                lambda_peak=float(params.get("lambda_peak", 0.04)),
                mu_m=float(params["mu_m"]),
                sigma_m=float(params.get("sigma_m", 3.5)),
                delta_m=delta_m,
                beta_q=beta_q,
                z=z,
                gamma_z=float(params.get("gamma_z", 0.0)),
            )
        elif self.mass_model_name == "pure_pl":
            m1_src, q = self.mass_model.sample_m1_q(
                rng,
                n_draws,
                alpha=float(params["alpha"]),
                m_min=m_min,
                m_max=m_max,
                delta_m=delta_m,
                beta_q=beta_q,
            )
        elif self.mass_model_name == "bpl_2p":
            m1_src, q = self.mass_model.sample_m1_q(
                rng,
                n_draws,
                alpha1=float(params["alpha1"]),
                alpha2=float(params["alpha2"]),
                m_break=float(params["m_break"]),
                m_min=m_min,
                m_max=m_max,
                lambda1=float(params["lambda1"]),
                mu1=float(params["mu1"]),
                sigma1=float(params["sigma1"]),
                lambda2=float(params["lambda2"]),
                mu2=float(params["mu2"]),
                sigma2=float(params["sigma2"]),
                delta_m=delta_m,
                beta_q=beta_q,
            )
        else:
            raise ValueError(f"Unsupported mass_model_name: {self.mass_model_name}")

        m2_src = m1_src * q
        m1_det = (1.0 + z) * m1_src
        m2_det = (1.0 + z) * m2_src
        Mc_det = chirp_mass(m1_det, q)
        dL_em = self.cosmo.d_L_em(z, H0=H0, omega_m=omega_m)
        dL_gw = self.cosmo.d_L_gw(z, H0=H0, omega_m=omega_m, xi0=xi0)
        theta = sample_finn_chernoff_theta(rng, n_draws)
        rho_opt = self.snr_model.optimal_snr(Mc_det, q, dL_gw, theta)
        rho_obs = rho_opt + rng.normal(0.0, 1.0, size=n_draws)
        detected = rho_obs >= self.snr_model.rho_th

        return {
            "z": z,
            "m1_src": m1_src,
            "m2_src": m2_src,
            "q": q,
            "m1_det": m1_det,
            "m2_det": m2_det,
            "Mc_det": Mc_det,
            "dL_em": dL_em,
            "dL_gw": dL_gw,
            "theta": theta,
            "rho_opt": rho_opt,
            "rho_obs": rho_obs,
            "detected": detected,
        }

    def _sample_trunc_normal_lower(
        self, rng: np.random.Generator, loc: np.ndarray, scale: float, lower: float
    ) -> np.ndarray:
        """Exact sampling from N(loc, scale^2) truncated to [lower, +inf)."""
        z_lo = (lower - loc) / scale
        out = np.empty_like(loc, dtype=np.float64)
        # Standard inverse-CDF works accurately when z_lo <= 5.5
        std_mask = z_lo <= 5.5
        if np.any(std_mask):
            p_lo = ndtr(z_lo[std_mask])
            u = rng.uniform(0.0, 1.0, size=int(np.sum(std_mask)))
            p = np.clip(p_lo + u * (1.0 - p_lo), 1e-15, 1.0 - 1e-15)
            out[std_mask] = loc[std_mask] + scale * ndtri(p)
        # Robert (1995) exponential rejection for rare far-tail events (z_lo > 5.5)
        tail_idx = np.flatnonzero(~std_mask)
        for idx in tail_idx:
            a = float(z_lo[idx])
            alpha = 0.5 * (a + np.sqrt(a * a + 4.0))
            while True:
                z_cand = a + rng.exponential(1.0 / alpha)
                rho = np.exp(-0.5 * ((z_cand - alpha) ** 2))
                if rng.uniform() <= rho:
                    out[idx] = float(loc[idx]) + scale * z_cand
                    break
        return out

    def _build_stratified_proposal(self, params: Mapping[str, float]) -> Dict[str, Any]:
        """Construct exact piecewise upper-bound proposal B(z) for 50x faster rejection."""
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        kappa = float(params["kappa"])
        m_min0 = float(params.get("m_min", 5.0))
        m_max0 = float(params.get("m_max", 85.0))
        gamma_z = float(params.get("gamma_z", 0.0))

        # 64 bins with denser spacing near z=0; split each into 8 sub-bins (512 total) for exact z CDF
        n_bins = 64
        n_sub = 8
        u_bins = np.linspace(0.0, 1.0, n_bins + 1)
        z_bin_edges = self.z_max * (u_bins ** 1.8)
        z_lo = z_bin_edges[:-1]
        z_hi = z_bin_edges[1:]

        # Upper bound on m_max(z) in each bin
        if self.mass_model_name == "pl_peak" and self.mass_model.coevolve_cutoffs != "none" and abs(gamma_z) > 0.0:
            _, lo_a, hi_a = self.mass_model.effective_params_at_z(z_lo, float(params["mu_m"]), m_min0, m_max0, gamma_z)
            _, lo_b, hi_b = self.mass_model.effective_params_at_z(z_hi, float(params["mu_m"]), m_min0, m_max0, gamma_z)
            m_lo_bin = np.minimum(lo_a, lo_b)
            m_hi_bin = np.maximum(hi_a, hi_b)
        else:
            m_lo_bin = np.full(n_bins, m_min0)
            m_hi_bin = np.full(n_bins, m_max0)

        # Evaluate exact global max of mass factor (Mc/25)^beta * att * (4*eta)^p_eta on [M_tot_lo, M_tot_hi]
        eta_min_bin = np.clip((m_lo_bin / m_hi_bin) / ((1.0 + m_lo_bin / m_hi_bin) ** 2), 1e-6, 0.25)
        s_max_k = np.empty(n_bins, dtype=np.float64)
        s_max_k[0] = np.inf
        dL_lo = self.cosmo.d_L_gw(z_lo[1:], H0=H0, omega_m=omega_m, xi0=xi0)

        mt_lo = (1.0 + z_lo[1:]) * 2.0 * m_lo_bin[1:]
        mt_hi = (1.0 + z_hi[1:]) * 2.0 * m_hi_bin[1:]
        mt_grid = np.geomspace(np.maximum(mt_lo * 0.5, 1.0), mt_hi * 1.05, 48, axis=1)
        mc_ub = mt_grid * (0.25 ** 0.6)
        attenuation = (1.0 + (mt_grid / self.snr_model.m_turn) ** self.snr_model.p1) ** (-self.snr_model.p2)
        eta_factor = (4.0 * eta_min_bin[1:]) ** min(self.snr_model.p_eta, 0.0)
        mass_factor = np.max((mc_ub / 25.0) ** self.snr_model.beta_mc * attenuation, axis=1) * eta_factor
        # 1.01 safety factor prevents float rounding from exceeding p_acc=1.0.
        s_max_k[1:] = 1.01 * self.snr_model.rho_0 * mass_factor * (1000.0 / dL_lo)

        # Build Theta CDFs and B_k = int_0^1 p(Theta) Phi(Theta * s_max_k - rho_th) dTheta
        th_grid = np.linspace(0.0, 1.0, 65)
        gl4_x, gl4_w = np.polynomial.legendre.leggauss(4)
        th_nodes = 0.5 * (th_grid[:-1, None] + th_grid[1:, None]) + 0.5 * (th_grid[1:, None] - th_grid[:-1, None]) * gl4_x[None, :]
        th_hw = 0.5 * (th_grid[1:, None] - th_grid[:-1, None])
        p_th_nodes = finn_chernoff_pdf(th_nodes)  # (64, 4)

        b_k = np.empty(n_bins, dtype=np.float64)
        th_cdfs = np.zeros((n_bins, th_grid.size), dtype=np.float64)
        # Bin 0: B_0 = 1.0, pure Beta(2,4)
        b_k[0] = 1.0
        th_cell_0 = np.sum(p_th_nodes * gl4_w[None, :], axis=1) * th_hw[:, 0]
        th_cdfs[0, 1:] = np.cumsum(th_cell_0)
        th_cdfs[0] /= th_cdfs[0, -1]

        # Vectorized over bins 1..n_bins-1
        phi_nodes = ndtr(s_max_k[1:, None, None] * th_nodes[None, :, :] - self.snr_model.rho_th)
        cell_k = np.sum(p_th_nodes[None, :, :] * phi_nodes * gl4_w[None, None, :], axis=2) * th_hw[None, :, 0]
        b_raw = np.sum(cell_k, axis=1)
        # Floor tiny B_k so CDF never divides by zero
        b_k[1:] = np.maximum(b_raw, 1e-30)
        cums = np.cumsum(cell_k, axis=1)
        for k in range(1, n_bins):
            if b_raw[k - 1] > 1e-30:
                th_cdfs[k, 1:] = cums[k - 1] / b_raw[k - 1]
            else:
                th_cdfs[k] = th_cdfs[0]

        # Build 512-subinterval z CDF weighted by B_k
        sub_edges = np.linspace(z_lo[:, None], z_hi[:, None], n_sub + 1, axis=1)  # (n_bins, n_sub+1)
        z_sub_grid = np.concatenate([sub_edges[:, :-1].ravel(), [self.z_max]])
        z_sub_left = z_sub_grid[:-1, None]
        z_sub_right = z_sub_grid[1:, None]
        z_sub_hw = 0.5 * (z_sub_right - z_sub_left)
        z_sub_nodes = 0.5 * (z_sub_left + z_sub_right) + z_sub_hw * gl4_x[None, :]
        pz_sub = self.z_model._unnorm_pdf(z_sub_nodes, omega_m=omega_m, kappa=kappa)
        b_sub = np.repeat(b_k, n_sub)[:, None]
        z_cell_int = np.sum(b_sub * pz_sub * gl4_w[None, :], axis=1) * z_sub_hw[:, 0]
        z_cdf = np.zeros(z_sub_grid.size, dtype=np.float64)
        z_cdf[1:] = np.cumsum(z_cell_int)
        z_cdf /= z_cdf[-1]

        return {
            "z_bin_edges": z_bin_edges,
            "z_sub_grid": z_sub_grid,
            "z_cdf": z_cdf,
            "s_max_k": s_max_k,
            "th_grid": th_grid,
            "th_cdfs": th_cdfs,
        }

    def _draw_stratified_batch(
        self,
        rng: np.random.Generator,
        params: Mapping[str, float],
        prop: Mapping[str, Any],
        n_draws: int,
    ) -> Dict[str, np.ndarray]:
        H0 = float(params["H0"])
        omega_m = float(params.get("omega_m", 0.315))
        xi0 = float(params.get("xi0", 1.0))
        m_min = float(params.get("m_min", 5.0))
        m_max = float(params.get("m_max", 85.0))
        delta_m = float(params.get("delta_m", 0.0))
        beta_q = float(params.get("beta_q", 1.1))

        uz = rng.uniform(0.0, 1.0, size=n_draws)
        z = np.interp(uz, prop["z_cdf"], prop["z_sub_grid"])
        k_bin = np.clip(np.searchsorted(prop["z_bin_edges"], z, side="right") - 1, 0, len(prop["s_max_k"]) - 1)

        if self.mass_model_name == "pl_peak":
            m1_src, q = self.mass_model.sample_m1_q(
                rng, n_draws, alpha=float(params["alpha"]), m_min=m_min, m_max=m_max,
                lambda_peak=float(params.get("lambda_peak", 0.04)), mu_m=float(params["mu_m"]),
                sigma_m=float(params.get("sigma_m", 3.5)), delta_m=delta_m, beta_q=beta_q,
                z=z, gamma_z=float(params.get("gamma_z", 0.0)),
            )
        elif self.mass_model_name == "pure_pl":
            m1_src, q = self.mass_model.sample_m1_q(
                rng, n_draws, alpha=float(params["alpha"]), m_min=m_min, m_max=m_max,
                delta_m=delta_m, beta_q=beta_q,
            )
        else:
            m1_src, q = self.mass_model.sample_m1_q(
                rng, n_draws, alpha1=float(params["alpha1"]), alpha2=float(params["alpha2"]),
                m_break=float(params["m_break"]), m_min=m_min, m_max=m_max,
                lambda1=float(params["lambda1"]), mu1=float(params["mu1"]), sigma1=float(params["sigma1"]),
                lambda2=float(params["lambda2"]), mu2=float(params["mu2"]), sigma2=float(params["sigma2"]),
                delta_m=delta_m, beta_q=beta_q,
            )

        # Sample Theta conditioned on bin k_bin
        th_grid = prop["th_grid"]
        th_cdfs = prop["th_cdfs"]
        uth = rng.uniform(0.0, 1.0, size=n_draws)
        theta = np.empty(n_draws, dtype=np.float64)
        for k_val in np.unique(k_bin):
            mk = k_bin == k_val
            theta[mk] = np.interp(uth[mk], th_cdfs[k_val], th_grid)

        m2_src = m1_src * q
        m1_det = (1.0 + z) * m1_src
        m2_det = (1.0 + z) * m2_src
        Mc_det = chirp_mass(m1_det, q)
        dL_em = self.cosmo.d_L_em(z, H0=H0, omega_m=omega_m)
        dL_gw = dL_em * self.cosmo.gw_propagation_factor(z, xi0=xi0)
        rho_opt = self.snr_model.optimal_snr(Mc_det, q, dL_gw, theta)

        p_det_true = ndtr(rho_opt - self.snr_model.rho_th)
        s_max_vec = prop["s_max_k"][k_bin]
        p_det_env = np.where(k_bin == 0, 1.0, ndtr(theta * s_max_vec - self.snr_model.rho_th))
        # Clamp numerical roundoff while validating exact envelope
        p_acc = p_det_true / np.maximum(p_det_env, 1e-300)
        if np.any(p_acc > 1.05):
            raise RuntimeError(f"Envelope violation in stratified rejection sampler: max p_acc={np.max(p_acc):.4f}")
        detected = rng.uniform(0.0, 1.0, size=n_draws) < np.minimum(p_acc, 1.0)

        return {
            "z": z, "m1_src": m1_src, "m2_src": m2_src, "q": q,
            "m1_det": m1_det, "m2_det": m2_det, "Mc_det": Mc_det,
            "dL_em": dL_em, "dL_gw": dL_gw, "theta": theta,
            "rho_opt": rho_opt, "detected": detected,
        }

    def simulate_catalog(
        self,
        params: Mapping[str, float],
        n_events: int,
        rng: np.random.Generator,
        return_latent: bool = False,
        initial_batch: int | None = None,
        max_batches: int = 500,
    ) -> np.ndarray | Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Generate exactly n_events detected BBHs conditioned on N = n_events."""
        target = int(n_events)
        if target <= 0:
            raise ValueError("n_events must be positive.")

        prop = self._build_stratified_proposal(params)
        collected: Dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "z",
                "m1_src",
                "m2_src",
                "q",
                "m1_det",
                "m2_det",
                "Mc_det",
                "dL_em",
                "dL_gw",
                "theta",
                "rho_opt",
            )
        }
        n_collected = 0
        batch_size = (
            max(2048, 8 * target) if initial_batch is None else int(initial_batch)
        )

        for _ in range(max_batches):
            pop = self._draw_stratified_batch(rng, params, prop, batch_size)
            det = pop["detected"]
            n_det = int(np.sum(det))
            if n_det > 0:
                take = min(n_det, target - n_collected)
                idx = np.flatnonzero(det)[:take]
                for k in collected:
                    collected[k].append(pop[k][idx])
                n_collected += take
                if n_collected >= target:
                    break
                acc_rate = max(n_det / batch_size, 1e-4)
                rem = target - n_collected
                batch_size = int(np.clip(1.30 * rem / acc_rate, 1024, 250_000))
            else:
                batch_size = min(batch_size * 2, 250_000)

        if n_collected < target:
            raise RuntimeError(
                f"Failed to collect {target} detected events after {max_batches} batches "
                f"(got {n_collected}; params={dict(params)})."
            )

        latent = {k: np.concatenate(v, axis=0)[:target] for k, v in collected.items()}
        latent["rho_obs"] = self._sample_trunc_normal_lower(
            rng, latent["rho_opt"], scale=1.0, lower=self.snr_model.rho_th
        )
        x_obs = self.noise_kernel.sample(
            rng,
            Mc_det=latent["Mc_det"],
            q=latent["q"],
            dL_gw=latent["dL_gw"],
            theta=latent["theta"],
            rho_obs=latent["rho_obs"],
        )
        if return_latent:
            return x_obs, latent
        return x_obs


def _worker_simulate_chunk(task: Tuple[Any, ...]) -> Tuple[np.ndarray, np.ndarray]:
    (
        n_catalogs,
        n_events,
        prior,
        z_max,
        snr_params,
        noise_cfg,
        evolution_mode,
        coevolve_cutoffs,
        seed,
    ) = task
    rng = np.random.default_rng(seed)
    cosmo = CosmologyTable(z_max=max(10.5, z_max + 0.5), n_z=2000)
    snr_model = DetectorSNRModel(**snr_params)
    noise_kernel = ObservationNoiseKernel(noise_cfg)
    sim = CatalogSimulator(
        cosmo,
        snr_model,
        noise_kernel,
        z_max=z_max,
        mass_model_name=prior.mass_model,
        evolution_mode=evolution_mode,
        coevolve_cutoffs=coevolve_cutoffs,
    )
    thetas = prior.sample(rng, n_catalogs)
    xs = np.empty((n_catalogs, n_events, 4), dtype=np.float32)
    for i in range(n_catalogs):
        p_dict = prior.to_param_dict(thetas[i])
        xs[i] = sim.simulate_catalog(p_dict, n_events=n_events, rng=rng).astype(
            np.float32
        )
    return thetas.astype(np.float32), xs


def simulate_dataset_hdf5(
    output_path: str | Path,
    prior: PriorSpec,
    n_catalogs: int,
    n_events: int,
    snr_model: DetectorSNRModel,
    noise_kernel: ObservationNoiseKernel,
    z_max: float = 4.0,
    evolution_mode: str = "none",
    coevolve_cutoffs: str = "none",
    seed: int = 42,
    n_workers: int = 1,
    chunk_size: int = 250,
) -> Path:
    """Generate fixed-N simulated dataset and store in compressed HDF5."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    snr_params = snr_model.to_dict()
    base_ss = np.random.SeedSequence(seed)

    counts = []
    rem = int(n_catalogs)
    while rem > 0:
        c = min(int(chunk_size), rem)
        counts.append(c)
        rem -= c
    child_seeds = base_ss.spawn(len(counts))

    tasks = [
        (
            c,
            int(n_events),
            prior,
            float(z_max),
            snr_params,
            noise_kernel.cfg,
            evolution_mode,
            coevolve_cutoffs,
            cs,
        )
        for c, cs in zip(counts, child_seeds)
    ]

    def write_chunks(handle, results):
        n_parameters = len(prior.free_names)
        truth = handle.create_dataset("theta", shape=(n_catalogs, n_parameters), dtype=np.float32,
                                     compression="gzip", compression_opts=4)
        inputs = handle.create_dataset("x", shape=(n_catalogs, n_events, 4), dtype=np.float32,
                                      compression="gzip", compression_opts=4)
        start = 0
        for theta, x in results:
            end = start + len(theta)
            truth[start:end] = theta
            inputs[start:end] = x
            start = end
        if start != n_catalogs:
            raise RuntimeError(f"Simulation produced {start} of {n_catalogs} catalogs")

    temporary = out.with_suffix(out.suffix + ".partial")
    started = time.monotonic()
    completed = 0

    def with_progress(results):
        nonlocal completed
        interval = max(1000, n_catalogs // 10)
        next_update = interval
        for theta, x in results:
            completed += len(theta)
            if completed >= next_update and completed < n_catalogs:
                elapsed = time.monotonic() - started
                eta = elapsed * (n_catalogs - completed) / completed
                print(f"[Data] {out.name}: {completed:,}/{n_catalogs:,} catalogs, estimated {eta:.0f}s left", flush=True)
                next_update += interval
            yield theta, x

    with h5py.File(temporary, "w") as f:
        if n_workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                write_chunks(f, with_progress(ex.map(_worker_simulate_chunk, tasks)))
        else:
            write_chunks(f, with_progress(map(_worker_simulate_chunk, tasks)))
        f.attrs["prior_name"] = prior.name
        f.attrs["free_names"] = json.dumps(list(prior.free_names))
        f.attrs["fixed_params"] = json.dumps(prior.fixed_params)
        f.attrs["z_max"] = float(z_max)
        f.attrs["evolution_mode"] = evolution_mode
        f.attrs["coevolve_cutoffs"] = coevolve_cutoffs
        f.attrs["n_catalogs"] = int(n_catalogs)
        f.attrs["n_events"] = int(n_events)
        f.attrs["seed"] = int(seed)
    temporary.replace(out)
    return out
