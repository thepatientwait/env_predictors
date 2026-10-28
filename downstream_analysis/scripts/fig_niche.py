"""Realised (where species are found) vs fundamental (genome-based growth temperature) niche.

A, B  realised median vs optimum, species with a measured optimum (calibration set) and with a genome-predicted optimum
C     offset (realised median - optimum) of both groups, with the single-offset calibration band
D     share of supported species per phylum that are called colder / warmer than expected (calibrated rule)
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


def hexpanel(ax, df, title):
    x, y = df["ogt"].to_numpy(), df["realised_q50"].to_numpy()
    lim = (min(x.min(), y.min()) - 2, max(x.max(), y.max()) + 2)
    hb = ax.hexbin(x, y, gridsize=35, mincnt=1, extent=lim + lim, cmap=density_cmap(), norm=LogNorm(vmin=1), linewidths=0.1)
    ax.plot(lim, lim, ls="--", lw=0.8, color=THEME["ref_line"])
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Genome-based optimum growth temperature (\u00b0C)")
    ax.set_ylabel("Realised: median sample temperature (\u00b0C)")
    ax.set_title(f"{title} ($n$ = {df.height})")
    return hb


def main():
    apply_style(STYLE)
    niche = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000)       # supported species only
    fit = pl.read_csv(snakemake.input["fit"]).row(0, named=True)
    cal = niche.filter(pl.col("ogt_is_measured"))
    pred = niche.filter(~pl.col("ogt_is_measured"))
    med, sd = float(fit["global_median_offset"]), float(fit["global_robust_sd"])

    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.0)), squeeze=False)
    hb = hexpanel(axes[0, 0], cal, "Measured optimum")
    hexpanel(axes[0, 1], pred, "Genome-predicted optimum")
    fig.colorbar(hb, ax=axes[0, :], shrink=0.6, pad=0.02, label="Species per bin")

    ax = axes[1, 0]
    bins = np.linspace(-40, 40, 41)
    for df, label, color in ((cal, "Measured optimum (calibration)", "#0072B2"), (pred, "Predicted optimum", "#CC79A7")):
        ax.hist(df["delta_median_ogt"].clip(-40, 40).to_numpy(), bins=bins, density=True, alpha=0.5, color=tc(color), label=label, linewidth=0)
    ax.axvline(med, color=THEME["fg"], lw=0.8)
    ax.axvspan(med - 2 * sd, med + 2 * sd, color=THEME["muted"], alpha=0.25, lw=0)
    ax.set_xlabel("Realised median $-$ optimum (\u00b0C)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=S(6), loc="upper left")

    ax = axes[1, 1]
    top = niche.group_by("phylum").len().filter(pl.col("len") >= 30).sort("len", descending=True).head(12)["phylum"].to_list()
    rows = []
    for ph in top:
        sub = niche.filter(pl.col("phylum") == ph)
        rows.append((ph, (sub["direction"] == "colder").sum() / sub.height, (sub["direction"] == "warmer").sum() / sub.height))
    rows.sort(key=lambda r: r[1] + r[2])
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=tc("#0072B2"), label="Found colder than expected")
    ax.barh(y, [r[2] for r in rows], left=[r[1] for r in rows], color=tc("#D55E00"), label="Found warmer than expected")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Share of supported species disagreeing")
    ax.legend(fontsize=S(6), loc="lower right")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"single-offset calibration {med:.2f} +- {sd:.2f}; {cal.height} calibration and {pred.height} predicted species")


if __name__ == "__main__":
    main()
