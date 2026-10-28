"""Uncertainty of the realised niche.

A  example niches of well-sampled species with a measured optimum: q05-q95 (thin) and q25-q75 (thick) of the sample temperatures, the 95 % bootstrap
   interval of the median, and the genome-based Tmin-Topt-Tmax
B  standard error of the median against the number of samples
C  standard error from study sampling alone against study sampling + sample prediction error (q50 and the tail quantiles)
D  check of the bootstrap standard errors: differences between estimates from two random halves of a species' studies, divided by their combined
   standard error, should follow a standard normal distribution
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm
from scipy import stats

from common.plotting import THEME, S, apply_style, density_cmap, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]


def main():
    apply_style(STYLE)
    calls = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000)
    comp = pl.read_csv(snakemake.input["components"])
    z = pl.read_csv(snakemake.input["z_check"])
    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.2)), squeeze=False)

    ax = axes[0, 0]
    ex = calls.filter(pl.col("ogt_is_measured") & (pl.col("realised_n_samples") >= 100) & (pl.col("realised_n_bioprojects") >= 10)).sort("ogt")
    if ex.height:
        ex = ex[np.linspace(0, ex.height - 1, min(14, ex.height)).astype(int).tolist()]
    for i, r in enumerate(ex.iter_rows(named=True)):
        y = i
        ax.plot([r["tmin"], r["tmax"]], [y + 0.28] * 2, color=THEME["muted"], lw=1.2)
        ax.plot(r["ogt"], y + 0.28, marker="D", ms=S(3), color=tc("#D55E00"), zorder=4)
        ax.plot([r["realised_q05"], r["realised_q95"]], [y] * 2, color=tc("#56B4E9"), lw=1)
        ax.plot([r["realised_q25"], r["realised_q75"]], [y] * 2, color=tc("#0072B2"), lw=3)
        ax.plot([r["h_q50_lo"], r["h_q50_hi"]], [y - 0.22] * 2, color=THEME["fg"], lw=1.2)
        ax.plot(r["realised_q50"], y, marker="o", ms=S(3), color=THEME["fg"], zorder=4)
    ax.set_yticks(range(ex.height)); ax.set_yticklabels([s.replace("_", " ")[:26] for s in ex["species"]], fontsize=S(5))
    ax.set_xlabel("Temperature (\u00b0C)")
    ax.plot([], [], color=THEME["muted"], lw=1.2, label="Genome Tmin\u2013Tmax (\u25c6 Topt)")
    ax.plot([], [], color=tc("#0072B2"), lw=3, label="Realised q25\u2013q75 (q05\u2013q95 thin)")
    ax.plot([], [], color=THEME["fg"], lw=1.2, label="95% CI of the median")
    ax.legend(fontsize=S(5), loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=1, frameon=False)

    ax = axes[0, 1]
    d = calls.drop_nulls(["h_q50_se"]).filter(pl.col("h_q50_se") > 0)
    x, y = np.log10(d["realised_n_samples"].to_numpy()), np.log10(d["h_q50_se"].to_numpy())
    ax.hexbin(x, y, gridsize=35, mincnt=1, cmap=density_cmap(), norm=LogNorm(vmin=1), linewidths=0.1)
    edges = np.quantile(x, np.linspace(0, 1, 9))
    mid = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    med = [np.median(y[(x >= a) & (x <= b)]) for a, b in zip(edges[:-1], edges[1:])]
    ax.plot(mid, med, color=THEME["fit_line"], lw=1.4, label="Median")
    ax.set_xlabel("Samples of the species (log$_{10}$)")
    ax.set_ylabel("Standard error of the median (log$_{10}$ \u00b0C)")
    ax.legend(fontsize=S(5.5), loc="upper right")

    ax = axes[1, 0]
    for stat, color, label in (("q50", "#0072B2", "median"), ("q05", "#56B4E9", "q05"), ("q95", "#D55E00", "q95")):
        a, b = comp[f"se_{stat}_study"].to_numpy(), comp[f"se_{stat}_total"].to_numpy()
        ok = (a > 0) & (b > 0)
        ax.scatter(a[ok], b[ok], s=S(3), alpha=0.35, linewidths=0, color=tc(color), label=label)
    lim = [0.05, 40]
    ax.plot(lim, lim, ls="--", lw=0.8, color=THEME["ref_line"])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("SE from study sampling alone (\u00b0C)")
    ax.set_ylabel("SE incl. sample prediction error (\u00b0C)")
    ax.legend(fontsize=S(5.5), loc="upper left", markerscale=2.5)

    ax = axes[1, 1]
    zz = z.filter(pl.col("stat") == "q50")["z"].drop_nulls().to_numpy()
    zz = zz[np.isfinite(zz)]
    ax.hist(np.clip(zz, -5, 5), bins=np.linspace(-5, 5, 41), density=True, color=tc("#0072B2"), alpha=0.7, linewidth=0)
    g = np.linspace(-5, 5, 200)
    ax.plot(g, stats.norm.pdf(g), color=THEME["fit_line"], lw=1.3, label="Standard normal")
    ax.set_xlabel("Standardised difference between half-sample medians")
    ax.set_ylabel("Density")
    ax.text(0.04, 0.95, f"SD = {zz.std(ddof=1):.2f} (robust {1.4826 * np.median(np.abs(zz - np.median(zz))):.2f})\n|z| < 1.96: {np.mean(np.abs(zz) < 1.96):.0%}",
            transform=ax.transAxes, va="top", fontsize=S(6), color=THEME["fg"])
    ax.legend(fontsize=S(5.5), loc="upper right")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"SD of the standardised half-sample differences: {zz.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
