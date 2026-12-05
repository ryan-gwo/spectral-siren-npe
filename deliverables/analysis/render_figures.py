"""Draw vector research and projection figures from the final audit and fixed caches."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import binom

from spectral_siren_npe.cosmology import CosmologyTable


ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "deliverables"
INK, TEAL, OCHRE, MUTED, GRID, RED = "#132B3A", "#007B73", "#A75617", "#4E666F", "#CAD9D9", "#A74740"
UNIT = r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]"


def read(path):
    return json.loads(path.read_text())


def level(p, probs=(.68, .95)):
    weights = np.ones_like(p)
    weights[[0, -1]] *= .5
    weights[:, [0, -1]] *= .5
    order = np.argsort(p.ravel())[::-1]
    cdf = np.cumsum((p * weights).ravel()[order])
    cdf /= cdf[-1]
    return sorted(p.ravel()[order[np.searchsorted(cdf, c)]] for c in probs)


def style(presentation):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 13.5 if presentation else 10,
        "axes.labelsize": 14 if presentation else 10.5,
        "axes.titlesize": 15 if presentation else 11,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.titlecolor": INK,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.alpha": .58,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "legend.fontsize": 12 if presentation else 9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans", "savefig.facecolor": "white",
    })


def save(fig, folder, name, raster=False):
    fig.savefig(folder / f"{name}.pdf")
    if raster:
        fig.savefig(folder / f"{name}.svg")
    plt.close(fig)


def plot_mass_scale(folder):
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    distance = np.linspace(0, 3800, 241)
    cosmo = CosmologyTable()
    for h0, color, ls in ((50, MUTED, ":"), (70, TEAL, "-"), (90, OCHRE, "--")):
        z = cosmo.z_from_dL_gw(distance, h0, .315)
        ax.plot(distance / 1000, 35*(1+z), color=color, lw=2.3, ls=ls,
                label=rf"$H_0={h0}$")
    ax.set(xlabel=r"$d_L$ [Gpc]", ylabel=r"Redshifted peak mass [$M_\odot$]",
           xlim=(0, 3.8), ylim=(34, 70))
    ax.legend(title=r"[km s$^{-1}$ Mpc$^{-1}$]", loc="upper left", ncol=1)
    save(fig, folder, "mass_scale", raster=True)


def plot_overlays(folder, raw, cases, titles, name, audit=None, refined_npe=None):
    fig, axes = plt.subplots(1, len(cases), figsize=(4.45*len(cases), 4.25),
                             sharex=True, sharey=True)
    h, mu = raw["h"], raw["mu"]
    for i, ax, ttl in zip(cases, axes, titles):
        k = list(raw["ids"]).index(i)
        post_hbi, npe = raw["hbi"][k], raw["npe"][k]
        ax.contour(h, mu, post_hbi.T, levels=level(post_hbi), colors=[INK], linewidths=1.8)
        hn, mn = h, mu
        if refined_npe and i in refined_npe:
            hn, mn, npe = refined_npe[i]
        ax.contour(hn, mn, npe.T, levels=level(npe), colors=[TEAL], linestyles="--", linewidths=2)
        if audit is not None and i in audit:
            refined = audit[i]
            ax.contour(h, mu, refined.T, levels=level(refined, (.68,)),
                       colors=[RED], linestyles=":", linewidths=1.8)
        th = raw["truth"][k]
        ax.scatter(th[0], th[1], marker="*", s=130, color=OCHRE, edgecolor="white", zorder=10)
        ax.set(xlim=(40,120), ylim=(25,45), xticks=[40,60,80,100,120],
               yticks=[25,30,35,40,45], xlabel=UNIT, title=f"#{i}  {ttl}")
    axes[0].set_ylabel(r"$\mu_m$ [$M_\odot$]")
    fig.subplots_adjust(top=.79, bottom=.16, left=.095 if len(cases) == 2 else .067, right=.981, wspace=.14)
    fig.legend(handles=[
        Line2D([], [], color=INK, lw=2, label="Grid HBI"),
        Line2D([], [], color=TEAL, ls="--", lw=2.1, label="DeepSets + NSF"),
        *([Line2D([], [], color=RED, ls=":", lw=2, label="Refined HBI (68%, #1)")] if audit else []),
        Line2D([], [], color=OCHRE, marker="*", ls="", ms=11, label="Injected truth")],
        loc="upper center", bbox_to_anchor=(.5,.98), ncols=4)
    save(fig, folder, name, raster=True)


def plot_sbc(folder, sbc):
    fig, axes = plt.subplots(1, 2, figsize=(9.2,3.7), sharey=True)
    n = sbc["m_catalogs"]
    bins = len(sbc["sbc"]["H0"]["hist_counts"])
    center = (np.arange(bins)+.5)/bins
    lo, hi = binom.ppf([.025,.975], n, 1/bins)
    for j, (param, title) in enumerate((("H0", r"$H_0$"), ("mu_m", r"$\mu_m$"))):
        a = axes[j]
        rec = sbc["sbc"][param]
        a.axhspan(lo, hi, fc=GRID, alpha=.65)
        a.axhline(n/bins, color=MUTED, ls="--", lw=1.3)
        a.bar(center, rec["hist_counts"], color=TEAL, width=.87/bins)
        a.set(xlabel="Normalized rank", title=f"{title}   KS p = {rec['ks_pvalue']:.3f}",
              xlim=(0,1), ylim=(0,82))
    axes[0].set_ylabel("Catalogs per bin")
    fig.subplots_adjust(top=.86, left=.105, right=.985, bottom=.22, wspace=.22)
    save(fig, folder, "sbc_ranks", raster=True)


def plot_calibration(folder, original, repeat):
    fig, axes = plt.subplots(1, 3, figsize=(10.8,3.75), sharex=True, sharey=True)
    nom = np.linspace(.05,.97,100)
    lo, hi = binom.ppf(.025,1000,nom)/1000, binom.ppf(.975,1000,nom)/1000
    for ax, title, a, b in zip(axes, (r"$H_0$", r"$\mu_m$", "Joint TARP"),
        [original["marginal_coverage"][p] for p in ("H0","mu_m")]+[original["tarp"]],
        [repeat["marginal_coverage"][p] for p in ("H0","mu_m")]+[repeat["tarp"]]):
        ax.fill_between(nom,lo,hi,color=GRID,alpha=.65)
        ax.plot([0,1],[0,1],color=MUTED,ls=":",lw=1.3)
        for rec, color, marker, lab in [(a, TEAL, "o", "Original"), (b, OCHRE, "s", "Draw repeat")]:
            ax.plot([r["nominal"] for r in rec["curve"]],
                    [r["empirical"] for r in rec["curve"]], color=color, marker=marker,
                    ms=4.1, lw=1.6, label=lab)
        ax.set(xlim=(0,1),ylim=(0,1),title=title,xlabel="Nominal probability")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Empirical coverage")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncols=2,bbox_to_anchor=(.54,1))
    fig.subplots_adjust(top=.76, bottom=.19, left=.09, right=.99, wspace=.16)
    save(fig, folder, "coverage", raster=True)


def plot_precision(folder, precision, rows, raw):
    k = list(raw["ids"]).index(0)
    h, mu = raw["h"], raw["mu"]
    p = np.trapezoid(raw["npe"][k], mu, axis=1)
    f = rows["fractional_sd_over_median"]*100
    med = precision["precision"]["fractional_sd_over_median"]["0.5"]*100
    quartiles = np.quantile(f,[.25,.75])
    fig, ax = plt.subplots(1,2,figsize=(10,4.0))
    ax[0].axvspan(*quartiles,color=GRID,alpha=.56)
    ax[0].hist(f, bins=np.arange(0, max(30, f.max()+2), 1.0), color=TEAL, edgecolor="white")
    ax[0].axvline(med, color=INK, ls="--",lw=2)
    ax[0].set(xlim=(0,max(26,np.ceil(f.max()))),title="1,000 held-out catalogs",
              xlabel="Posterior SD / posterior median [%]", ylabel="Catalog count")
    ax[1].plot(h,np.full_like(h,1/80),color=MUTED,ls="--",lw=1.7,label="Uniform prior")
    ax[1].plot(h,p,color=TEAL,lw=2.3,label="DeepSets posterior")
    ax[1].axvline(raw["truth"][k][0],color=OCHRE,ls=":",lw=2,label="Injected value")
    lo, hi = rows["H0_q16"][0], rows["H0_q84"][0]
    ax[1].fill_between(h,0,p,where=(h>=lo)&(h<=hi),color=TEAL,alpha=.15,label="Central 68%")
    ax[1].set(xlim=(40,120),ylim=(0,None),title="Example catalog #0",xlabel=UNIT,ylabel="Density")
    ax[1].legend(loc="upper left", fontsize=10)
    fig.subplots_adjust(top=.87,bottom=.22,left=.094,right=.983,wspace=.34)
    save(fig,folder,"h0_precision",raster=True)


def plot_errors(folder, rows):
    fig, axs = plt.subplots(1,2,figsize=(10,4.0))
    g = rows["H0_truth"]
    ax = axs[0]
    ax.vlines(g,rows["H0_q16"],rows["H0_q84"],color=TEAL,alpha=.09,lw=.6)
    ax.scatter(g,rows["posterior_median"],color=TEAL,s=8,alpha=.45,edgecolors="none")
    ax.plot([40,120],[40,120],color=INK,ls="--",lw=1.5)
    ax.set(xlim=(40,120),ylim=(40,120),xlabel="Injected H₀",ylabel="Posterior H₀ median",
           title=r"Both axes in km s$^{-1}$ Mpc$^{-1}$")
    axs[1].hist(rows["standardized_median_error"],bins=33,color=TEAL,edgecolor="white")
    axs[1].axvline(0,color=INK,ls="--",lw=1.7)
    axs[1].set(xlabel="(Posterior median − truth) / posterior SD",ylabel="Catalog count",
               title="Standardized median error")
    fig.subplots_adjust(top=.85,bottom=.23,left=.085,right=.988,wspace=.28)
    save(fig,folder,"h0_errors",raster=True)


def plot_benchmark(folder, bench):
    fig, ax = plt.subplots(1,2,figsize=(10,4.3))
    for a, field, title in [(ax[0],"med","Posterior median"),(ax[1],"w68","68% interval width")]:
        x = np.array([r[f"hbi_H0_{field}"] for r in bench])
        y = np.array([r[f"npe_H0_{field}"] for r in bench])
        edge = np.array([r["boundary_stratum"] for r in bench])
        l, u = min(x.min(), y.min()), max(x.max(), y.max())
        d = (u-l)*.09
        a.plot([l-d,u+d],[l-d,u+d],color=MUTED,ls="--",lw=1.3)
        a.scatter(x[~edge],y[~edge],color=TEAL,s=28,label="Interior injection")
        a.scatter(x[edge],y[edge],color=OCHRE,marker="D",s=28,label="Near prior edge")
        for i, r in enumerate(bench):
            if r["catalog_id"] in (1,19,24,29):
                a.annotate(f"#{r['catalog_id']}",(x[i],y[i]),xytext=(6,-8 if field=="w68" else 7),
                           textcoords="offset points",fontsize=9,color=INK)
        a.set(title=title,xlim=(l-d,u+d),ylim=(l-d,u+d),xlabel="Grid HBI",ylabel="DeepSets + NSF")
        a.set_aspect("equal",adjustable="box")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncols=2,bbox_to_anchor=(.525,1.015))
    fig.subplots_adjust(top=.79,bottom=.17,left=.09,right=.995,wspace=.30)
    save(fig,folder,"benchmark",raster=True)


def plot_shift(folder, domain):
    keys = ("ln detector-frame chirp mass","mass ratio q","ln luminosity distance","ln-distance uncertainty")
    feat = domain["features"]
    ratios = [feat[k]["observed_wasserstein"]/feat[k]["simulated_wasserstein_95th_percentile"] for k in keys]
    z = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8.9,4.1))
    ax.barh(z,ratios,height=.5,color=[MUTED if r<1 else TEAL for r in ratios])
    ax.axvline(1,color=INK,ls="--", lw=1.6)
    for i,val in enumerate(ratios):
        ax.text(val+.045,i,f"{val:.2f}×",va="center")
    ax.invert_yaxis()
    ax.set(yticks=z,yticklabels=["Log chirp mass","Mass ratio q","Log distance","Log-distance uncertainty"],
           xlabel="Observed W₁ / simulated 95th percentile",xlim=(0,5.2))
    fig.subplots_adjust(top=.965,bottom=.21,left=.34,right=.976)
    save(fig,folder,"domain_shift",raster=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    v = D / "validation"
    prec = read(v / "stage_a_precision.json")
    original = read(ROOT / "results/phase2/stage_a_metrics.json")["sbc_deepsets_nsf"]
    newer = prec["repeat_calibration_1000_draws_original_catalogs"]
    domain = read(v / "gwtc5_reaudit.json")["domain_shift_recomputed"]
    rows = np.genfromtxt(v / "stage_a_catalog_precision.csv", delimiter=",", names=True)
    refined = {1: np.load(args.scratch / "refined_case_1.npz")["final"]}
    with np.load(args.scratch / "npe_refined_case_3.npz") as density:
        refined_npe = {3: (density["h"], density["mu"], density["npe"])}
    with np.load(args.scratch / "benchmark_densities.npz") as raw:
        for name in ("publication_quality","presentation_quality"):
            dest = D / "figures" / name
            style(name=="presentation_quality")
            plot_mass_scale(dest)
            plot_sbc(dest, original)
            plot_calibration(dest, original, newer)
            plot_overlays(dest,raw,[0,3],["Interior injection","Near prior edge"],"posterior_agreement",
                          refined_npe=refined_npe)
            plot_overlays(dest,raw,[1,29,24],["Largest W₁","Largest median shift","Largest width change"],
                          "worst_cases",audit=refined)
            plot_precision(dest,prec,rows,raw)
            plot_errors(dest, rows)
            plot_benchmark(dest, prec["benchmark"]["historical_case_diagnostics"])
            plot_shift(dest, domain)


if __name__ == "__main__":
    main()
