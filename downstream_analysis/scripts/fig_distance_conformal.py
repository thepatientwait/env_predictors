"""Interval width and coverage against the distance to the labelled data (all out-of-bioproject, see distance_conformal.py).

One row per target.
  A  cut-off curve: keep only samples up to a distance cut-off and recalibrate within them. x = share of unlabelled samples that
     qualify, y = mean interval width (solid), pooled interval width (dashed). Numbers on the curve = coverage.
  B  half-width per distance bin: distance-binned vs pooled vs normalised (continuous) intervals
  C  coverage per distance bin of the same three intervals; dashed = nominal level
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D

from common.naming import TARGET_LABELS, TARGET_UNITS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
LEVEL = float(snakemake.params["level"])
METHODS = [("distbin", "Distance-binned", "#0072B2", "D"), ("normalised", "Normalised (continuous)", "#009E73", "^"),
           ("pooled", "Pooled", "#999999", "o")]


def main():
    apply_style(STYLE)
    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(fig_width(VIS), fig_height(VIS, 2.8 * len(TARGETS) + 0.9)), squeeze=False,
                             constrained_layout=True)
    for i, target in enumerate(TARGETS):
        label, unit = TARGET_LABELS.get(target, target), TARGET_UNITS.get(target, "")
        curve = pl.read_csv(snakemake.input["curves"][i]).sort("cutoff_prob")
        bins = pl.read_csv(snakemake.input["bins"][i]).filter(pl.col("domain") == "all").sort("bin")

        ax = axes[i, 0]
        x = 100 * curve["unlabelled_share"].to_numpy()
        ax.plot(x, curve["width"], color=tc("#0072B2"), marker="D", ms=S(3.5), lw=S(1.2), zorder=3)
        ax.plot(x, curve["width_pooled_all"], color=THEME["muted"], ls="--", lw=1.0, zorder=2)
        for xi, yi, c in zip(x, curve["width"], curve["coverage"]):
            ax.annotate(f"{c:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=S(5))
        ax.set_xlim(-3, 103)
        ax.set_ylim(0, float(max(curve["width_pooled_all"].max(), curve["width"].max())) * 1.2)
        ax.set_xlabel("Unlabelled samples within the distance cut-off (%)")
        ax.set_ylabel(f"Interval width ({unit})")
        ax.set_title(f"{label}\nCut-off curve (coverage on points)", fontsize=S(6.5))

        xb = np.arange(bins.height)
        labels = [f"{lo:.2g}\u2013\n{hi:.2g}" for lo, hi in zip(bins["dist_lo"], bins["dist_hi"])]
        for k, (key, name, color, marker) in enumerate(METHODS):
            off = (k - 1) * 0.26
            axes[i, 1].bar(xb + off, bins[f"width_{key}"] / 2, width=0.24, color=tc(color), zorder=3)
            axes[i, 2].scatter(xb + off, bins[f"coverage_{key}"], color=tc(color), marker=marker, s=S(16), zorder=3)
        for j, ax in ((1, axes[i, 1]), (2, axes[i, 2])):
            ax.set_xticks(xb)
            ax.set_xticklabels(labels, fontsize=S(5.5))
            ax.set_xlabel("Relative kNN distance (equal-count bins)")
        axes[i, 1].set_ylabel(f"Interval half-width ({unit})")
        axes[i, 1].set_title("Half-width per distance bin", fontsize=S(6.5))
        axes[i, 2].axhline(LEVEL, ls="--", color=THEME["muted"], lw=1.0)
        axes[i, 2].set_ylim(0.4, 1.02)
        axes[i, 2].set_ylabel(f"Coverage ({int(LEVEL * 100)}% intervals)")
        axes[i, 2].set_title("Coverage per distance bin", fontsize=S(6.5))
    handles = [Line2D([0], [0], marker=m, ls="", color=tc(c), label=n) for _, n, c, m in METHODS]
    handles += [Line2D([0], [0], color=tc("#0072B2"), marker="D", label="Recalibrated within cut-off"),
                Line2D([0], [0], color=THEME["muted"], ls="--", label="Pooled interval / nominal level")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
