"""Conformal interval coverage (top) and width (bottom) at the headline level, by feature set.

Dashed line = nominal level. Calibration on random CV residuals under-covers new studies / groups;
calibrating with leave-one-group-out residuals restores coverage at the price of wider intervals.
"""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import add_labels
from common.naming import TARGET_LABELS, TARGET_UNITS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
LEVEL = float(snakemake.params["level"])
FACTOR = snakemake.params["factor"]          # group factor shown for the group-shift schemes

SCHEMES = [  # (label, calibration, evaluation, colour, marker)
    ("Random CV $\\rightarrow$ test", "cv", "test", "#999999", "o"),
    ("Random CV $\\rightarrow$ new " + FACTOR, "cv", f"logo:{FACTOR}", "#E69F00", "s"),
    ("Leave-one-" + FACTOR + "-out $\\rightarrow$ new " + FACTOR, f"logo_loo:{FACTOR}", f"logo:{FACTOR}", "#009E73", "D"),
    ("Leave-one-" + FACTOR + "-out $\\rightarrow$ test", f"logo:{FACTOR}", "test", "#0072B2", "^"),
]


def main():
    apply_style(STYLE)
    cov = add_labels(pl.read_csv(snakemake.input["coverage"])).filter(pl.col("level") == LEVEL)
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 4.4)), sharex="col", squeeze=False)
    for j, target in enumerate(TARGETS):
        sub = cov.filter(pl.col("target") == target)
        order = sub.filter((pl.col("calibration") == "cv") & (pl.col("evaluation") == "test")).sort("coverage", descending=True)["feature_label"].to_list()
        for k, (label, cal, ev, color, marker) in enumerate(SCHEMES):
            s = sub.filter((pl.col("calibration") == cal) & (pl.col("evaluation") == ev))
            x = [order.index(l) + (k - 1.5) * 0.15 for l in s["feature_label"]]
            axes[0, j].scatter(x, s["coverage"], color=tc(color), marker=marker, s=S(16), label=label, zorder=3)
            axes[1, j].scatter(x, s["width"], color=tc(color), marker=marker, s=S(16), zorder=3)
        axes[0, j].axhline(LEVEL, ls="--", color=THEME["muted"], lw=0.8, zorder=1)
        axes[0, j].set_title(TARGET_LABELS.get(target, target))
        axes[0, j].set_ylabel(f"Coverage ({int(LEVEL * 100)}% intervals)")
        axes[1, j].set_ylabel(f"Interval width ({TARGET_UNITS.get(target, '')})")
        axes[1, j].set_xticks(range(len(order)))
        axes[1, j].set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=S(5.5))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
