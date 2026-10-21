"""Measured vs predicted hexbin for the top model of each target: Train CV (top) and Test (bottom)."""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import read_predictions
from common.naming import TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import S, apply_style, fig_height, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TOP = snakemake.input["top_models"]
KEYS = lambda c: (c["feature_type"], c["sub_type"], c["target"], c["model"])
COMBOS = list(snakemake.params["combos"])
TEST_FILES = dict(zip(map(KEYS, COMBOS), snakemake.input["test_results"]))
CV_FILES = dict(zip(map(KEYS, COMBOS), snakemake.input["cv_results"]))
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
SPLITS = [("Train (10-fold CV)", CV_FILES), ("Test (held out)", TEST_FILES)]


def main():
    apply_style(STYLE)
    top = pl.read_csv(TOP)
    rows = [r for t in TARGETS for r in top.filter(pl.col("target") == t).iter_rows(named=True)]
    fig, axes = plt.subplots(len(SPLITS), len(rows), figsize=(fig_width(VIS), fig_height(VIS, 5.6)), squeeze=False)
    collections = []
    for i, (split_name, files) in enumerate(SPLITS):
        for j, row in enumerate(rows):
            ax = axes[i, j]
            preds = read_predictions(files[KEYS(row)])
            collections.append(hexbin_panel(ax, preds["real"].to_numpy(), preds["pred"].to_numpy(),
                                            TARGET_UNITS.get(row["target"], ""), VIS["hexbin_gridsize"]))
            if i == 0:
                ax.set_title(f"{TARGET_LABELS.get(row['target'], row['target'])}: {feature_label(row['feature_type'], row['sub_type'])}")
            if j == 0:
                ax.annotate(split_name, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90, va="center",
                            ha="center", fontweight="bold")
            if i == 0:
                ax.set_xlabel("")
            if j > 0:
                ax.set_ylabel("")
    share_color_limits(collections)
    cbar = fig.colorbar(collections[-1], ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("Samples per bin")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
