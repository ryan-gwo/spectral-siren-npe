"""Build projection figures and editable exhibit coordinates from audited Stage A inputs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import binom
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "deliverables"
sys.path.insert(0, str(D / "analysis"))
from render_figures import level
from stage_a_audit import load_model, read_json, write_json
from spectral_siren_npe.cosmology import CosmologyTable
from spectral_siren_npe.populations import STAGE_PRIORS, RedshiftRateModel, chirp_mass, truncated_normal_pdf, truncated_powerlaw_pdf
from spectral_siren_npe.selection import DetectorSNRModel

THEME = read_json(D / "presentation/editorial_theme.json")
COLORS = THEME["colors"]
PAPER, INK, MUTED, GRID = (COLORS[name] for name in ("paper", "ink", "mute", "soft"))
TEAL, TEAL_SOFT, SLATE, OCHRE = (COLORS[name] for name in ("teal", "haze", "ruler", "warm"))
HUNIT = r"[$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]"


def set_style(projector=False):
    font_dir = Path(os.environ.get("SPECTRAL_TERMES_FONT_DIR", Path.home() / "Library/Fonts"))
    for face in THEME["fonts"].values():
        font = font_dir / (face.lower() + ".otf")
        if not font.exists():
            raise FileNotFoundError(f"Missing reference font {font}. Set SPECTRAL_TERMES_FONT_DIR to the local font directory.")
        font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font_dir / "texgyretermes-regular.otf").get_name()
    plt.rcParams.update({
        "font.family": family, "font.size": 20 if projector else 15,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.labelsize": 21 if projector else 16,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "xtick.labelsize": 20 if projector else 15, "ytick.labelsize": 20 if projector else 15,
        "axes.linewidth": .85, "xtick.major.size": 4.0, "ytick.major.size": 4.0,
        "mathtext.fontset": "stix", "pdf.fonttype": 3,
    })


def make_figure(width, height, background=PAPER):
    return plt.figure(figsize=(width, height), facecolor=background)


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", transparent=True)
    plt.close(fig)


def redshift_tracks(out, cosmo, projector=False):
    fig = make_figure(9.55, 5.55)
    ax = fig.add_axes([.122, .16, .785, .79])
    ax.set_facecolor("none")
    d = np.linspace(0, 3.8, 241)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.axvline(2.0, color=SLATE, lw=1.05, alpha=.8)
    for h0, color, ls in ((50, SLATE, "--"), (70, TEAL, "-"), (90, OCHRE, "-")):
        y = 35 * (1 + cosmo.z_from_dL_gw(d*1000, h0, .315))
        at_two = 35 * (1+cosmo.z_from_dL_gw(2000, h0, .315))
        ax.plot(d, y, color=color, lw=2.7, ls=ls, solid_capstyle="round")
        ax.scatter(2, at_two, color=color, zorder=5, s=29, edgecolor=PAPER, linewidth=.7)
        ax.annotate(str(h0), (3.8, y[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", ha="left", color=INK, fontsize=20 if projector else 15,
                    annotation_clip=False)
    ax.text(3.80, 65.8, r"$H_0$" + "\n" + HUNIT, fontsize=16 if projector else 13,
            ha="center", va="bottom", color=MUTED, linespacing=1.17)
    ax.set(xlim=(0, 3.94), ylim=(33, 70), xticks=[0,1,2,3], yticks=[35,45,55,65],
           xlabel=r"Luminosity distance $d_L$ [Gpc]", ylabel=r"Detector-frame peak mass [$\mathrm{M_\odot}$]")
    ax.xaxis.set_label_coords(.49, -.115)
    ax.yaxis.set_label_coords(-.080, .5)
    save(fig, out, "redshift_tracks")


@torch.inference_mode()
def posterior_panels(out, cfg, projector=False):
    torch.set_num_threads(2)
    model, _, _ = load_model(cfg)
    with (ROOT / cfg["checkpoint_dir"] / "stage_a_hbi_benchmark_25.pkl").open("rb") as handle:
        cache = pickle.load(handle)  # original local numerical grids
    with h5py.File(ROOT / cfg["dataset_dir"] / "stage_a_n150_test_sbc.h5") as data:
        fig = make_figure(14.14, 5.16)
        for slot, (index, res) in enumerate(((0, 120), (3, 481))):
            ref = cache["hbi_results"][cache["bench_indices"].index(index)]
            h, mu, ph = (ref[k] for k in ("H0_grid","mu_grid","post_pdf"))
            assert np.isclose(np.trapezoid(np.trapezoid(ph, mu, axis=1), h), 1)
            h_new = np.linspace(h[0], h[-1], res)
            mu_new = np.linspace(mu[0], mu[-1], res)
            hh, mm = np.meshgrid(h_new, mu_new, indexing="ij")
            query = torch.from_numpy(np.stack((hh.ravel(), mm.ravel()), axis=-1).astype(np.float32))[:, None]
            context = model.encode(torch.from_numpy(data["x"][index:index+1]))
            lp = torch.cat([model.head.log_prob_box(b, context, z_box=torch.ones(1))
                            for b in query.split(1024)]).numpy().reshape(res,res).astype(np.float64)
            npe = np.exp(lp - lp.max())
            npe /= np.trapezoid(np.trapezoid(npe, mu_new, axis=1), h_new)
            ax = fig.add_axes([.081 + .502*slot, .14, .397, .825])
            ax.set_facecolor("none")
            lh = level(ph)
            ln = level(npe)
            ax.contourf(h, mu, ph.T, levels=[*lh, ph.max()],
                        colors=[COLORS["neutralWash"], COLORS["neutralFill"]], zorder=2)
            ax.contour(h, mu, ph.T, levels=lh, colors=INK, linewidths=[1.25,2.35], zorder=3)
            ax.contour(h_new, mu_new, npe.T, levels=ln, colors=TEAL,
                       linewidths=[1.55,2.70], linestyles=[(0,(5,3)), (0,(5,2.7))], zorder=4)
            th = data["theta"][index]
            ax.scatter(th[0], th[1], marker="D", s=57, c=OCHRE, ec=PAPER, linewidth=1.0, zorder=6)
            ax.axhline(45, c=SLATE, lw=.95, zorder=1)
            ax.set(xlim=(40,120), ylim=(25,46.0), xticks=[40,60,80,100,120], yticks=[25,30,35,40,45],
                   xlabel=r"$H_0$ " + HUNIT)
            if slot == 1:
                ax.text(118.4,45.22,"Upper prior limit",ha="right",va="bottom",
                        fontsize=16 if projector else 11.4,color=MUTED)
            ax.xaxis.set_label_coords(.5,-.105)
            if slot == 0:
                ax.set_ylabel(r"Source mass peak $\mu_m$ [$\mathrm{M_\odot}$]")
                ax.yaxis.set_label_coords(-.090, .5)
            ax.set_axisbelow(True)
            ax.grid(color=GRID, alpha=.6, lw=.63)
        save(fig, out, "joint_posteriors")


def calibration(out, phase, projector=False):
    fig = make_figure(7.60, 6.75)
    ax = fig.add_axes([.16,.18,.77,.78])
    ax.set_facecolor("none")
    n = phase["m_catalogs"]
    nominal = np.linspace(0,1,201)
    ax.fill_between(nominal, binom.ppf(.025,n,nominal)/n, binom.ppf(.975,n,nominal)/n,
                    color=TEAL_SOFT, alpha=.92, linewidth=0)
    ax.plot([0,1],[0,1], c=SLATE, lw=1.55, ls=(0,(5,4)), alpha=.9)
    for rec, color, marker, side in ((phase["marginal_coverage"]["H0"],TEAL,"o",True),
                                     (phase["tarp"],OCHRE,"s",False)):
        rows = rec["curve"]
        x, y = [r["nominal"] for r in rows], [r["empirical"] for r in rows]
        ax.plot(x,y, color=color, lw=1.65, ls="-" if side else (0,(4,2.5)),
                marker=marker, ms=6.4, mec=color, mew=1.35,
                mfc=color if side else PAPER, zorder=4 if side else 5)
        y90 = rec["gates"]["90%"]["empirical"]
        ax.scatter(.90,y90,s=120,marker=marker, c=color if side else PAPER, ec=color,
                   linewidth=1.5,zorder=8 if side else 9)
    ax.set(xlim=(0,1), ylim=(0,1), xticks=np.linspace(0,1,6), yticks=np.linspace(0,1,6),
           xlabel="Nominal probability", ylabel="Empirical coverage")
    ax.xaxis.set_label_coords(.50,-.12)
    ax.yaxis.set_label_coords(-.14,.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(color=GRID,alpha=.65,lw=.7)
    ax.set_axisbelow(True)
    ax.text(.045,.94,"95% pointwise band", transform=ax.transAxes, color=MUTED,
            fontsize=17 if projector else 12.8)
    save(fig,out,"coverage")


def uncertainty(out, rows, results, projector=False):
    fig = make_figure(8.2,5.05)
    ax = fig.add_axes([.132,.205,.826,.72])
    ax.set_facecolor("none")
    precision = rows["fractional_sd_over_median"]*100
    rec = results["h0_precision"]["fractional_sd_over_median"]
    q25, med, q75 = [rec[k]*100 for k in ("0.25","0.5","0.75")]
    assert np.isclose(np.median(precision),med,rtol=1e-7)
    high = max(21, int(np.ceil(precision.max())))
    ax.axvspan(q25,q75,color=TEAL_SOFT, alpha=.88)
    count, _, _ = ax.hist(precision,bins=np.arange(0,high+1),color=TEAL,
                           linewidth=1.15, edgecolor=PAPER)
    ymax = 1.18*count.max()
    ax.axvline(med, c=INK, ls=(0,(4,4)), lw=1.65)
    ax.text(q75+.17,.94*ymax,"Middle half of catalogs", color=MUTED, fontsize=18 if projector else 12.5,
            ha="left", va="center")
    ax.set(xlim=(0,high), ylim=(0,ymax), xticks=np.arange(0,high,5),
           yticks=[0,50,100,150], xlabel="Posterior SD / posterior median [%]", ylabel="Catalog count")
    ax.xaxis.set_label_coords(.53,-.14)
    ax.grid(axis="y",color=GRID,lw=.68,alpha=.75)
    ax.set_axisbelow(True)
    save(fig,out,"precision_histogram")


def formula(out, name, tex, fontsize=31):
    # Equations use STIX fonts from TrueType files. Keep the embedded live text there.
    with plt.rc_context({"pdf.fonttype": 42}):
        fig = make_figure(6.0, .85)
        fig.text(.5,.5,tex,ha="center",va="center",color=INK,fontsize=fontsize)
        fig.savefig(out / f"{name}.pdf", transparent=True, bbox_inches="tight", pad_inches=.07)
        plt.close(fig)


def editable_curves(cfg, cosmo):
    # Newtonian/quadrupole strain from 0.55 to 0.016 seconds before coalescence.
    # h_plus is face-on and normalized for display. No merger or ringdown is drawn.
    solar_time = 6.67430e-11 * 1.98840987e30 / 299792458.0**3
    m = 30*solar_time
    tau = np.linspace(.55,.016,461)
    frequency = (5/(256*tau))**(3/8) / (np.pi*m**(5/8))
    phase = -2*(tau/(5*m))**(5/8)
    envelope = (frequency / frequency[-1])**(2/3)
    wave = envelope * np.cos(phase)
    d = np.linspace(170,4500,81)
    fixed_mass = 26.0
    z = cosmo.z_from_dL_gw(d, 70, .315)
    selection = DetectorSNRModel.from_yaml(ROOT / cfg["calibrated_snr_yaml"])
    det = selection.p_det(chirp_mass(fixed_mass, .8)*(1+z), .8, d)
    m1 = np.geomspace(5.00001,85.0,91)
    static = dict(STAGE_PRIORS["stage_a"].fixed_params)
    p = (1-static["lambda_peak"])*truncated_powerlaw_pdf(m1,static["alpha"],5,85)
    p += static["lambda_peak"]*truncated_normal_pdf(m1,35,static["sigma_m"],5,85)
    source_z = np.linspace(0,4,81)
    redshift_density = RedshiftRateModel(cosmo,z_max=4).pdf(source_z,omega_m=.315,kappa=2.7)
    map_distance = np.linspace(0, 3800, 81)
    detector_mass_ratio = 1 + cosmo.z_from_dL_gw(map_distance, 70, .315)
    with h5py.File(ROOT / cfg["dataset_dir"] / "stage_a_n150_test_sbc.h5") as data:
        catalog = data["x"][24]
    return {
        "chirp": {"tau_start_sec": float(tau[0]),"tau_end_sec": float(tau[-1]),
                  "chirp_mass_det_msun": 30, "frequency_bounds_Hz": [float(frequency[0]),float(frequency[-1])],
                  "wave": wave.tolist(), "envelope": envelope.tolist()},
        "physical_distributions": {"log10_primary_mass_density": np.log10(np.maximum(p, 1e-10)).tolist(),
                                   "redshift_density": redshift_density.tolist(),
                                   "detector_peak_mass_ratio": detector_mass_ratio.tolist(),
                                   "selection_efficiency": det.tolist()},
        "catalog_24": [[float(d),float(m)] for d,m in zip(catalog[:,2],catalog[:,0])],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--projector", action="store_true", help="Regenerate only the four charts with larger labels")
    args = p.parse_args()
    out = args.out or (D / "figures/presentation_quality" / ("projector" if args.projector else "editorial"))
    out.mkdir(parents=True,exist_ok=True)
    cfg = yaml.safe_load((ROOT/"configs/stage_a_2d.yaml").read_text())
    final = read_json(D/"validation/final_metrics.json")
    phase = read_json(ROOT/"results/phase2/stage_a_metrics.json")
    rows = np.genfromtxt(D/"validation/stage_a_catalog_precision.csv",names=True,delimiter=",")
    cosmo = CosmologyTable()
    set_style(args.projector)
    redshift_tracks(out,cosmo,args.projector)
    posterior_panels(out,cfg,args.projector)
    calibration(out,phase["sbc_deepsets_nsf"],args.projector)
    uncertainty(out,rows,final,args.projector)
    if not args.projector:
        formula(out,"redshift_equation",r"$m_{\mathrm{det}}=(1+z)\,m_{\mathrm{src}}$",32)
        formula(out,"negative_degeneracy",r"$H_0\,\uparrow \qquad \mu_m\,\downarrow$",34)
        formula(out,"bayes_equation",r"$p(\theta\mid D)\propto p(D\mid\theta)\,\pi(\theta)$",31)
        write_json(out/"editable_curves.json", editable_curves(cfg,cosmo))


if __name__ == "__main__":
    main()
