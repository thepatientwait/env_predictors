"""LOGO R2 per group factor next to the held-out test R2, for every feature set."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.loaders import add_labels, drop_diverged
from common.naming import FACTOR_COLORS, FACTOR_LABELS, TARGET_LABELS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

LOGO = snakemake.input["logo_metrics"]
TEST = snakemake.input["test_metrics"]
CV = snakemake.input["cv_metrics"]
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
    logo = drop_diverged(add_labels(pl.read_csv(LOGO, schema_overrides={"comment": pl.Utf8})), ["r2"])
    test = drop_diverged(add_labels(pl.read_csv(TEST)), ["r2"])
    cv = drop_diverged(add_labels(pl.read_csv(CV)), ["r2"])

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 3.0)), sharey=True, squeeze=False)
    axes = axes[0]
    width = 0.7 / len(FACTORS)
    for ax, target in zip(axes, TARGETS):
        t = test.filter(pl.col("target") == target).sort("r2", descending=True)
        order = t["feature_label"].to_list()
        for k, factor in enumerate(FACTORS):
            sub = logo.filter((pl.col("target") == target) & (pl.col("factor") == factor) & pl.col("feature_label").is_in(order))
            used = factor not in excluded(target)
            x = [order.index(l) - 0.35 + width * (k + 0.5) for l in sub["feature_label"]]
            ax.scatter(x, sub["r2"], s=S(18), marker="o", zorder=3,
                       facecolor=tc(FACTOR_COLORS.get(factor, "#888888")) if used else "none",
                       edgecolor=tc(FACTOR_COLORS.get(factor, "#888888")), linewidth=0.9)
        ax.scatter(range(len(order)), t["r2"], marker="_", s=S(260), color=THEME["fg"], linewidth=S(1.4), zorder=4)
        c = cv.filter((pl.col("target") == target) & pl.col("feature_label").is_in(order))
        ax.scatter([order.index(l) for l in c["feature_label"]], c["r2"], marker="D", s=S(14), color=tc("#999999"),
                   zorder=4)
        ax.axhline(0, color=THEME["muted"], lw=0.5, zorder=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_title(TARGET_LABELS.get(target, target))
    axes[0].set_ylabel("$R^2$")
    handles = [plt.Line2D([], [], marker="_", ls="", color=THEME["fg"], ms=S(9), mew=1.4, label="Held-out test"),
               plt.Line2D([], [], marker="D", ls="", color=tc("#999999"), ms=S(3.5), label="Train (10-fold CV)")]
    handles += [plt.Line2D([], [], marker="o", ls="", color=tc(FACTOR_COLORS.get(f, "#888888")), ms=S(4.5),
                           label=f"LOGO: {FACTOR_LABELS.get(f, f)}") for f in FACTORS]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="none", color="0.4", ms=S(4.5), label="Hollow: not in score"))
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
