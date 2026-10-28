"""Reliability of the realised niche and sensitivity to the support thresholds.

A  split-half reliability (Spearman-Brown corrected correlation of two estimates from random halves of the studies), by statistic
B  the same for the median by number of samples of the species
C  species kept for each combination of minimum samples and minimum studies
D  correlation of the median with the measured optimum for each combination (calibration species)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
STAT_NAMES = {"q05": "Cold limit (q05)", "q50": "Median", "q95": "Warm limit (q95)", "bp_balanced_mean": "Study-balanced mean"}


def heat(ax, th, col, fmt, label, cmap):
    ms = sorted(th["min_samples"].unique().to_list())
    mb = sorted(th["min_bioprojects"].unique().to_list())
    M = np.full((len(mb), len(ms)), np.nan)
    for r in th.iter_rows(named=True):
        if r.get(col) is not None:
            M[mb.index(r["min_bioprojects"]), ms.index(r["min_samples"])] = r[col]
    im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms)
    ax.set_yticks(range(len(mb))); ax.set_yticklabels(mb)
    ax.set_xlabel("Minimum samples"); ax.set_ylabel("Minimum studies")
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i in range(len(mb)):
        for j in range(len(ms)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=S(5), color="white" if (M[i, j] - lo) / (hi - lo + 1e-12) > 0.45 else "black")
    plt.colorbar(im, ax=ax, shrink=0.8, label=label)


def main():
    apply_style(STYLE)
    rel = pl.read_csv(snakemake.input["reliability"])
    by_n = pl.read_csv(snakemake.input["reliability_by_n"])
    th = pl.read_csv(snakemake.input["threshold_sensitivity"])
    cmap = plt.get_cmap(THEME["cmap"])
    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.0)), squeeze=False)

    ax = axes[0, 0]
    stats_ = [s for s in STAT_NAMES if s in rel["stat"].unique().to_list()]
    g = rel.group_by("stat").agg(pl.col("spearman_brown").mean().alias("m"), pl.col("spearman_brown").std().alias("sd"), pl.col("n_species").mean().alias("n"))
    y = np.arange(len(stats_))[::-1]
    m = [float(g.filter(pl.col("stat") == s)["m"][0]) for s in stats_]
    sd = [float(g.filter(pl.col("stat") == s)["sd"][0] or 0) for s in stats_]
    ax.barh(y, m, xerr=sd, color=tc("#0072B2"), capsize=2)
    for yi, v in zip(y, m):
        ax.text(0.02, yi, f"{v:.2f}", va="center", fontsize=S(6), color="white")
    ax.set_yticks(y); ax.set_yticklabels([STAT_NAMES[s] for s in stats_])
    ax.set_xlim(0, 1.0); ax.set_xlabel("Split-half reliability (Spearman\u2013Brown)")

    ax = axes[0, 1]
    if by_n.height:
        gb = by_n.group_by("n_samples_low").agg(pl.col("spearman_brown").mean().alias("m"), pl.col("spearman_brown").std().alias("sd"), pl.col("mad").mean().alias("mad"),
                                                pl.col("n_species").mean().alias("n")).sort("n_samples_low")
        lab = [f">={lo}" for lo in gb["n_samples_low"]]
        ax.errorbar(range(gb.height), gb["m"], yerr=gb["sd"].fill_null(0), fmt="o-", color=tc("#0072B2"), capsize=2)
        ax.set_xticks(range(gb.height)); ax.set_xticklabels(lab, fontsize=S(6))
        ax2 = ax.twinx()
        ax2.plot(range(gb.height), gb["mad"], "s--", color=tc("#D55E00"), ms=S(3))
        ax2.set_ylabel("Median |difference| of halves (\u00b0C)", color=tc("#D55E00"))
    ax.set_xlabel("Samples of the species (both halves)")
    ax.set_ylabel("Reliability of the median")

    heat(axes[1, 0], th, "n_supported", lambda v: f"{v / 1000:.1f}k", "Supported species", cmap)
    col = "r_vs_measured_optimum" if "r_vs_measured_optimum" in th.columns else "n_supported"
    heat(axes[1, 1], th, col, lambda v: f"{v:.2f}", "$r$ with measured optimum" if col != "n_supported" else "Supported species", cmap)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("reliability: " + str({s: round(v, 3) for s, v in zip(stats_, m)}))


if __name__ == "__main__":
    main()
