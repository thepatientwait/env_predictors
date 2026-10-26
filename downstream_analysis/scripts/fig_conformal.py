"""Conformal interval coverage (top) and width (bottom) at the headline level, by feature set.

Dashed line = nominal level. Calibration on random CV residuals under-covers new studies / groups;
calibrating with leave-one-group-out residuals restores coverage at the price of wider intervals. The width row draws each
width once: the two random-CV schemes share one interval (grey), the two leave-one-group-out schemes have almost the same one.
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
    # one feature-set order for every panel (best random-CV coverage first, averaged over targets)
    base = cov.filter((pl.col("calibration") == "cv") & (pl.col("evaluation") == "test"))
    order = base.group_by("feature_label").agg(pl.col("coverage").mean()).sort("coverage", descending=True)["feature_label"].to_list()
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 4.6)), sharex="col", squeeze=False,
                             constrained_layout=True)
    for j, target in enumerate(TARGETS):
        sub = cov.filter(pl.col("target") == target)
        for k, (label, cal, ev, color, marker) in enumerate(SCHEMES):
            s = sub.filter((pl.col("calibration") == cal) & (pl.col("evaluation") == ev))
            x = [order.index(l) + (k - 1.5) * 0.16 for l in s["feature_label"]]
            axes[0, j].scatter(x, s["coverage"], color=tc(color), marker=marker, s=S(16), label=label, zorder=3)
            # width depends only on the calibration set, so schemes sharing one are drawn once (the first of them)
            if k in (0, 2, 3):
                axes[1, j].scatter(x, s["width"], color=tc(color), marker=marker, s=S(16), zorder=3)
        axes[0, j].axhline(LEVEL, ls="--", color=THEME["muted"], lw=0.8, zorder=1)
        axes[0, j].text(len(order) - 0.45, LEVEL + 0.004, f"nominal {int(LEVEL * 100)}%", ha="right", va="bottom",
                        fontsize=S(5.5), color=THEME["muted"])
        axes[0, j].set_ylim(0.5, 1.02)
        axes[0, j].set_title(TARGET_LABELS.get(target, target))
        axes[0, j].set_ylabel(f"Coverage ({int(LEVEL * 100)}% intervals)")
        axes[1, j].set_ylabel(f"Interval width ({TARGET_UNITS.get(target, '')})")
        axes[1, j].set_ylim(bottom=0)
        axes[1, j].set_xticks(range(len(order)))
        axes[1, j].set_xticklabels([l.replace(" (", "\n(") for l in order], fontsize=S(5.5))
        axes[1, j].set_xlim(-0.6, len(order) - 0.4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
