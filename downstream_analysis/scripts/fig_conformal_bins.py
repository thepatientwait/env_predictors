"""Binned (Mondrian) conformal intervals of the top model per target.

Calibration errors are leave-one-bioproject-out errors (a held-out study never calibrates its own bin), split into equal-count
bins of the PREDICTED value. Top: the 90 % error quantile of each bin (= interval half-width) against the pooled one.
Bottom: coverage per bin when a held-out bioproject is predicted with the pooled quantile or with its bin's quantile (both
calibrated on the other bioprojects); the dashed line is the nominal level.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common.naming import TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
LEVEL = float(snakemake.params["level"])
FACTOR = snakemake.params["factor"]
BIN_COLOR, POOL_COLOR = "#0072B2", "#999999"


def edge_label(lo, hi):
    return f"{lo:.3g}\u2013{hi:.3g}"


def main():
    apply_style(STYLE)
    top = pl.read_csv(snakemake.input["top_models"])
    bins = pl.read_csv(snakemake.input["bins"]).filter((pl.col("level") == LEVEL) & (pl.col("factor") == FACTOR))
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 4.6)), squeeze=False, constrained_layout=True)
    for j, target in enumerate(TARGETS):
        r = top.filter(pl.col("target") == target).row(0, named=True)
        b = bins.filter((pl.col("target") == target) & (pl.col("feature_type") == r["feature_type"])
                        & (pl.col("sub_type") == r["sub_type"]) & (pl.col("model") == r["model"])).sort("bin")
        if b.height == 0:
            logger.warning(f"no bins for {target}")
            continue
        x = np.arange(b.height)
        n = b["n"].to_numpy()
        ax = axes[0, j]
        ax.bar(x, b["q_bin"], width=0.62, color=tc(BIN_COLOR), zorder=3)
        ax.axhline(float(b["q_pooled"][0]), ls="--", color=THEME["muted"], lw=1.0, zorder=4)
        ax.set_ylabel(f"Interval half-width ({TARGET_UNITS.get(target, '')})")
        ax.set_title(f"{TARGET_LABELS.get(target, target)}: {feature_label(r['feature_type'], r['sub_type'])}")
        ax.set_xticks(x)
        ax.set_xticklabels([])
        ax = axes[1, j]
        ax.axhline(LEVEL, ls="--", color=THEME["muted"], lw=1.0, zorder=1)
        ax.scatter(x - 0.1, b["coverage_pooled"], color=tc(POOL_COLOR), marker="o", s=S(18), zorder=3)
        ax.scatter(x + 0.1, b["coverage_binned"], color=tc(BIN_COLOR), marker="D", s=S(18), zorder=3)
        ax.set_ylim(0.5, 1.02)
        ax.set_ylabel(f"Coverage ({int(LEVEL * 100)}% intervals)")
        ax.set_xticks(x)
        ax.set_xticklabels([edge_label(lo, hi) for lo, hi in zip(b["pred_lo"], b["pred_hi"])], fontsize=S(5.5))
        ax.set_xlabel(f"Predicted {TARGET_LABELS.get(target, target)} (equal-count bins, $n\\approx${int(np.median(n))} each)")
        ax.set_xlim(-0.6, b.height - 0.4)
        cov_b = float(np.nansum(b["coverage_binned"] * n) / n.sum())
        cov_p = float(np.nansum(b["coverage_pooled"] * n) / n.sum())
        ax.text(0.02, 0.04, f"overall: binned {cov_b:.2f}, pooled {cov_p:.2f}", transform=ax.transAxes, fontsize=S(5.5))
    handles = [Patch(facecolor=tc(BIN_COLOR), label="Bin quantile (half-width)"),
               Line2D([0], [0], color=THEME["muted"], ls="--", lw=1.0, label="Pooled quantile / nominal level"),
               Line2D([0], [0], marker="D", ls="", color=tc(BIN_COLOR), label="Coverage, binned intervals"),
               Line2D([0], [0], marker="o", ls="", color=tc(POOL_COLOR), label="Coverage, pooled interval")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
