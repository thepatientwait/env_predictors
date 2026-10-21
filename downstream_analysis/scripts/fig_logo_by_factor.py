"""LOGO R2 per group factor next to the held-out test R2, for every feature set."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.loaders import add_labels
from common.naming import FACTOR_COLORS, FACTOR_LABELS, TARGET_LABELS
from common.plotting import apply_style, fig_width, panel_labels, save_figure
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

LOGO = snakemake.input["logo_metrics"]
TEST = snakemake.input["test_metrics"]
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
SCORING = snakemake.params["scoring"]
FACTORS = list(snakemake.params["group_factors"])


def excluded(target):
    return set(SCORING["logo_exclude_factors"]) | set((SCORING.get("logo_exclude_by_target") or {}).get(target, []))


def main():
    apply_style(STYLE)
    logo = add_labels(pl.read_csv(LOGO, schema_overrides={"comment": pl.Utf8}))
    test = add_labels(pl.read_csv(TEST))

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(fig_width(VIS), 2.9), sharey=True, squeeze=False)
    axes = axes[0]
    width = 0.7 / len(FACTORS)
    for ax, target in zip(axes, TARGETS):
        t = test.filter(pl.col("target") == target).sort("r2", descending=True)
        order = t["feature_label"].to_list()
        for k, factor in enumerate(FACTORS):
            sub = logo.filter((pl.col("target") == target) & (pl.col("factor") == factor))
            used = factor not in excluded(target)
            x = [order.index(l) - 0.35 + width * (k + 0.5) for l in sub["feature_label"]]
            ax.scatter(x, sub["r2"], s=18, marker="o", zorder=3,
                       facecolor=FACTOR_COLORS.get(factor, "0.4") if used else "none",
                       edgecolor=FACTOR_COLORS.get(factor, "0.4"), linewidth=0.9)
        ax.scatter(range(len(order)), t["r2"], marker="_", s=260, color="black", linewidth=1.4, zorder=4)
        ax.axhline(0, color="0.6", lw=0.5, zorder=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_title(TARGET_LABELS.get(target, target))
    axes[0].set_ylabel("$R^2$")
    handles = [plt.Line2D([], [], marker="_", ls="", color="black", ms=9, mew=1.4, label="Held-out test")]
    handles += [plt.Line2D([], [], marker="o", ls="", color=FACTOR_COLORS.get(f, "0.4"), ms=4.5,
                           label=f"LOGO: {FACTOR_LABELS.get(f, f)}") for f in FACTORS]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="none", color="0.4", ms=4.5, label="Hollow: not in score"))
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
