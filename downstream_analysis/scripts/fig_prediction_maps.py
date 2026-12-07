"""Global maps of predicted (and measured) labels for the selected model of each target."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.loaders import load_top_predictions
from common.maps import draw_basemap, project
from common.naming import TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, seq_cmap
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
LAND = snakemake.input["land"]


def main():
    apply_style(STYLE)
    df = load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                              snakemake.input["metadata"]).drop_nulls(["latitude", "longitude"])
    width = fig_width(VIS)
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(width, width * 0.52 * len(TARGETS)), squeeze=False)
    axes = axes[:, 0]
    for ax, target in zip(axes, TARGETS):
        t = df.filter(pl.col("target") == target)
        lo, hi = np.percentile(t["value"], [1, 99])
        draw_basemap(ax, LAND, land=THEME["land"], edge=THEME["land_edge"], grid=THEME["muted"])
        pred = t.filter(pl.col("real_or_pred") == "pred").sort("value")
        real = t.filter(pl.col("real_or_pred") == "real")
        x, y = project(pred["longitude"], pred["latitude"])
        sc = ax.scatter(x, y, c=pred["value"], s=3, cmap=seq_cmap(), vmin=lo, vmax=hi, linewidths=0,
                        alpha=0.7, zorder=3, rasterized=True)
        xr, yr = project(real["longitude"], real["latitude"])
        ax.scatter(xr, yr, c=real["value"], s=9, cmap=seq_cmap(), vmin=lo, vmax=hi, edgecolors=THEME["fg"],
                   linewidths=0.4, zorder=4, rasterized=True)
        cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, aspect=50)
        unit = TARGET_UNITS.get(target, "")
        cbar.set_label(TARGET_LABELS.get(target, target) if unit == TARGET_LABELS.get(target) else f"{TARGET_LABELS.get(target, target)} ({unit})")
        ax.set_title(f"{TARGET_LABELS.get(target, target)}: {feature_label(t['feature_type'][0], t['sub_type'][0])} "
                     f"({pred.height} predicted; {real.height} measured, outlined)", loc="left", pad=10)
        logger.info(f"{target}: {pred.height} predicted and {real.height} measured samples mapped")
    for ax, letter in zip(axes, "ABCDEFG"):
        ax.text(-0.01, 1.12, letter, transform=ax.transAxes, fontsize=S(9), fontweight="bold", va="bottom")
    save_figure(fig, OUTPUTS, VIS["dpi"])


if __name__ == "__main__":
    main()
