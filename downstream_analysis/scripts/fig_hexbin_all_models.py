"""Supplement: measured vs predicted hexbin for every feature set (columns) and target (rows)."""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import read_predictions
from common.naming import TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import apply_style, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

BEST = snakemake.input["best_strategy"]
PRED_FILES = list(snakemake.input["test_results"])
COMBOS = list(snakemake.params["combos"])
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])

LOOKUP = {(c["feature_type"], c["sub_type"], c["target"], c["model"]): p for c, p in zip(COMBOS, PRED_FILES)}


def main():
    apply_style(STYLE)
    best = pl.read_csv(BEST)
    feature_types = best["feature_type"].unique(maintain_order=True).to_list()
    models = best["model"].unique(maintain_order=True).to_list()
    columns = [(ft, m) for ft in feature_types for m in models]

    width = fig_width(VIS)
    fig, axes = plt.subplots(len(TARGETS), len(columns), figsize=(width, width / len(columns) * len(TARGETS) * 1.05),
                             squeeze=False)
    collections = []
    for i, target in enumerate(TARGETS):
        for j, (ft, model) in enumerate(columns):
            ax = axes[i, j]
            row = best.filter((pl.col("target") == target) & (pl.col("feature_type") == ft) & (pl.col("model") == model))
            if row.height == 0:
                ax.set_visible(False)
                continue
            r = row.row(0, named=True)
            preds = read_predictions(LOOKUP[(ft, r["sub_type"], target, model)])
            collections.append(hexbin_panel(ax, preds["real"].to_numpy(), preds["pred"].to_numpy(),
                                            TARGET_UNITS.get(target, ""), VIS["hexbin_gridsize"] // 2))
            if i == 0:
                ax.set_title(feature_label(ft, r["sub_type"]), fontsize=6.5)
            if j > 0:
                ax.set_ylabel("")
            if i < len(TARGETS) - 1:
                ax.set_xlabel("")
            if j == 0:
                ax.annotate(TARGET_LABELS.get(target, target), xy=(-0.55, 0.5), xycoords="axes fraction",
                            rotation=90, va="center", ha="center", fontweight="bold")
    share_color_limits(collections)
    fig.colorbar(collections[-1], ax=axes, shrink=0.5, pad=0.01, label="Samples per bin")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
