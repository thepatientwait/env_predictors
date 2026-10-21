"""Test, LOGO and final R2 for each feature set, one panel per target."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.loaders import add_labels
from common.naming import MODEL_LABELS, MODEL_MARKERS, SCORE_COLORS, TARGET_LABELS
from common.plotting import apply_style, fig_width, panel_labels, save_figure
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

BEST = snakemake.input["best_strategy"]
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])

OFFSETS = {"Test": -0.22, "LOGO": 0.0, "Final": 0.22}


def main():
    apply_style(STYLE)
    best = add_labels(pl.read_csv(BEST))
    models = best["model"].unique(maintain_order=True).to_list()

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(fig_width(VIS), 2.9), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, target in zip(axes, TARGETS):
        sub = best.filter(pl.col("target") == target)
        order = (sub.group_by("feature_label").agg(pl.col("score").max())
                 .sort("score", descending=True)["feature_label"].to_list())
        for model in models:
            m = sub.filter(pl.col("model") == model)
            for series, col in (("Test", "test_r2"), ("LOGO", "logo_r2"), ("Final", "score")):
                x = [order.index(l) + OFFSETS[series] for l in m["feature_label"]]
                y = m[col].to_numpy()
                yerr = None
                if series == "Test":
                    yerr = np.vstack([y - m["test_r2_ci_low"].to_numpy(), m["test_r2_ci_high"].to_numpy() - y])
                ax.errorbar(x, y, yerr=yerr, fmt=MODEL_MARKERS.get(model, "o"), color=SCORE_COLORS[series],
                            ms=4.5, elinewidth=0.8, capsize=1.5, mec="white", mew=0.4, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.axhline(0, color="0.6", lw=0.5, zorder=1)
        ax.set_title(TARGET_LABELS.get(target, target))
    axes[0].set_ylabel("$R^2$")
    panel_labels(axes)

    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=s, ms=4.5) for s, c in SCORE_COLORS.items()]
    if len(models) > 1:
        handles += [plt.Line2D([], [], marker=MODEL_MARKERS.get(m, "o"), ls="", color="0.3",
                               label=MODEL_LABELS.get(m, m), ms=4.5) for m in models]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
