"""Niche breadth: how wide a temperature range are species found in, compared with their genome-based growth range?

A  realised breadth (q95 - q05 of sample temperatures) against the genome-based breadth (Tmax - Tmin)
B  ratio realised / fundamental breadth for species with measured and predicted optima
C  realised breadth by phylum (median, interquartile range)
D  realised breadth against the number of samples: breadth rises with sampling effort, which has to be kept in mind when comparing species
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm

from common.plotting import THEME, S, apply_style, density_cmap, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]


def main():
    apply_style(STYLE)
    d = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000).drop_nulls(["realised_breadth", "fund_breadth"])
    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.0)), squeeze=False)

    ax = axes[0, 0]
    hi = float(max(d["fund_breadth"].quantile(0.995), d["realised_breadth"].quantile(0.995)))
    ax.hexbin(d["fund_breadth"], d["realised_breadth"], gridsize=35, mincnt=1, extent=(0, hi, 0, hi), cmap=density_cmap(), norm=LogNorm(vmin=1), linewidths=0.1)
    ax.plot([0, hi], [0, hi], ls="--", lw=0.8, color=THEME["ref_line"])
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Genome-based breadth, Tmax $-$ Tmin (\u00b0C)")
    ax.set_ylabel("Realised breadth, q95 $-$ q05 (\u00b0C)")
    ax.text(0.97, 0.04, f"$n$ = {d.height}\nmedian realised = {float(d['realised_breadth'].median()):.1f}\u00b0C\nmedian genome = {float(d['fund_breadth'].median()):.1f}\u00b0C",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=S(6), color=THEME["fg"])

    ax = axes[0, 1]
    bins = np.linspace(0, 3, 31)
    for flt, label, color in ((True, "Measured optimum", "#0072B2"), (False, "Predicted optimum", "#CC79A7")):
        r = d.filter(pl.col("ogt_is_measured") == flt)["breadth_ratio"].drop_nulls().to_numpy()
        ax.hist(np.clip(r, 0, 3), bins=bins, density=True, alpha=0.55, color=tc(color), label=f"{label} ($n$ = {len(r)})", linewidth=0)
    ax.axvline(1, color=THEME["ref_line"], ls="--", lw=0.8)
    ax.set_xlabel("Realised / genome-based breadth")
    ax.set_ylabel("Density")
    ax.legend(fontsize=S(5.5), loc="upper right")

    ax = axes[1, 0]
    g = (d.group_by("phylum").agg(pl.len().alias("n"), pl.col("realised_breadth").median().alias("m"), pl.col("realised_breadth").quantile(0.25).alias("lo"),
                                  pl.col("realised_breadth").quantile(0.75).alias("hi"), pl.col("fund_breadth").median().alias("fm"))
         .filter(pl.col("n") >= 30).sort("n", descending=True).head(12).sort("m"))
    y = np.arange(g.height)
    ax.errorbar(g["m"], y, xerr=[g["m"] - g["lo"], g["hi"] - g["m"]], fmt="o", color=tc("#0072B2"), capsize=2, label="Realised")
    ax.scatter(g["fm"], y, marker="D", s=S(10), color=tc("#D55E00"), label="Genome-based (median)", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([f"{p} ({n})" for p, n in zip(g["phylum"], g["n"])], fontsize=S(6))
    ax.set_xlabel("Breadth (\u00b0C)")
    ax.legend(fontsize=S(5.5), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    ax = axes[1, 1]
    x = np.log10(d["realised_n_samples"].to_numpy())
    ax.hexbin(x, d["realised_breadth"], gridsize=35, mincnt=1, cmap=density_cmap(), norm=LogNorm(vmin=1), linewidths=0.1)
    edges = np.quantile(x, np.linspace(0, 1, 9))
    mid = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    med = [np.median(d["realised_breadth"].to_numpy()[(x >= a) & (x <= b)]) for a, b in zip(edges[:-1], edges[1:])]
    ax.plot(mid, med, color=THEME["fit_line"], lw=1.4, label="Median")
    ax.set_xlabel("Samples of the species (log$_{10}$)")
    ax.set_ylabel("Realised breadth (\u00b0C)")
    ax.legend(fontsize=S(5.5), loc="upper right")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"median realised breadth {float(d['realised_breadth'].median()):.1f}, genome-based {float(d['fund_breadth'].median()):.1f}")


if __name__ == "__main__":
    main()
