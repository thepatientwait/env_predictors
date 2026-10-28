"""Supplement: hexbin for every feature set (columns); rows are target x split (Train CV, Test)."""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import read_predictions
from common.naming import TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import S, apply_style, fig_height, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

BEST = snakemake.input["best_strategy"]
COMBOS = list(snakemake.params["combos"])
KEYS = lambda c: (c["feature_type"], c["sub_type"], c["target"], c["model"])
TEST_FILES = dict(zip(map(KEYS, COMBOS), snakemake.input["test_results"]))
CV_FILES = dict(zip(map(KEYS, COMBOS), snakemake.input["cv_results"]))
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
SPLITS = [("Train CV", CV_FILES), ("Test", TEST_FILES)]


def main():
    apply_style(STYLE)
    best = pl.read_csv(BEST)
    feature_types = best["feature_type"].unique(maintain_order=True).to_list()
    models = best["model"].unique(maintain_order=True).to_list()
    columns = [(ft, m) for ft in feature_types for m in models]
    rows = [(t, s) for t in TARGETS for s in SPLITS]

    width = fig_width(VIS)
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(width, width / len(columns) * len(rows) * 1.05), squeeze=False)
    collections = []
    for i, (target, (split_name, files)) in enumerate(rows):
        for j, (ft, model) in enumerate(columns):
            ax = axes[i, j]
            sel = best.filter((pl.col("target") == target) & (pl.col("feature_type") == ft) & (pl.col("model") == model))
            if sel.height == 0:
                ax.set_visible(False)
                continue
            r = sel.row(0, named=True)
            preds = read_predictions(files[(ft, r["sub_type"], target, model)])
            collections.append(hexbin_panel(ax, preds["real"].to_numpy(), preds["pred"].to_numpy(),
                                            TARGET_UNITS.get(target, ""), VIS["hexbin_gridsize"] // 2))
            if i == 0:
                ax.set_title(feature_label(ft, r["sub_type"]), fontsize=S(6.5))
            if j > 0:
                ax.set_ylabel("")
            if i < len(rows) - 1:
                ax.set_xlabel("")
            if j == 0:
                ax.annotate(f"{TARGET_LABELS.get(target, target)}\n{split_name}", xy=(-0.6, 0.5), xycoords="axes fraction",
                            rotation=90, va="center", ha="center", fontweight="bold", fontsize=S(6.5))
    share_color_limits(collections)
    fig.colorbar(collections[-1], ax=axes, shrink=0.5, pad=0.01, label="Samples per bin")
    panel_labels(axes[:, 0])      # one letter per row (target x split): 30+ panels would run out of letters
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
