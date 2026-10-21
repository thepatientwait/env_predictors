"""Measured vs predicted hexbin for the top model of each target."""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import read_predictions
from common.naming import TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import apply_style, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TOP = snakemake.input["top_models"]
PRED_FILES = list(snakemake.input["test_results"])
COMBOS = list(snakemake.params["combos"])
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])

LOOKUP = {(c["feature_type"], c["sub_type"], c["target"], c["model"]): p for c, p in zip(COMBOS, PRED_FILES)}


def main():
    apply_style(STYLE)
    top = pl.read_csv(TOP)
    rows = [r for t in TARGETS for r in top.filter(pl.col("target") == t).iter_rows(named=True)]
    fig, axes = plt.subplots(1, len(rows), figsize=(fig_width(VIS), 3.0), squeeze=False)
    axes = axes[0]
    collections = []
    for ax, row in zip(axes, rows):
        preds = read_predictions(LOOKUP[(row["feature_type"], row["sub_type"], row["target"], row["model"])])
        hb = hexbin_panel(ax, preds["real"].to_numpy(), preds["pred"].to_numpy(),
                          TARGET_UNITS.get(row["target"], ""), VIS["hexbin_gridsize"])
        collections.append(hb)
        ax.set_title(f"{TARGET_LABELS.get(row['target'], row['target'])}: {feature_label(row['feature_type'], row['sub_type'])}")
    norm = share_color_limits(collections)
    cbar = fig.colorbar(collections[-1], ax=list(axes), shrink=0.7, pad=0.02)
    cbar.set_label("Samples per bin")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
