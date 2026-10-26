"""Measured vs predicted on the test partition: the best single model and the ensembles with the lowest and the highest test RMSE.

One row per target. Columns: best single member (reference of the ensemble comparison), best ensemble strategy, mean-of-members. Colour
scale shared within a row so densities are comparable.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import TARGET_LABELS, TARGET_UNITS
from common.plotting import S, apply_style, fig_height, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
NAMES = {"mean": "Mean of members", "median": "Median of members", "invmse": "Inverse-MSE weights", "greedy": "Greedy selection",
         "stack": "Stacking", "stack_domain": "Stacking per domain"}


def main():
    apply_style(STYLE)
    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(fig_width(VIS), fig_height(VIS, 3.1 * len(TARGETS) + 0.4)), squeeze=False, constrained_layout=True)
    for i, target in enumerate(TARGETS):
        unit = TARGET_UNITS.get(target, "")
        p = pl.read_csv(snakemake.input["predictions"][i])
        m = pl.read_csv(snakemake.input["metrics"][i]).filter((pl.col("scheme") == "test") & (pl.col("stratum") == "all"))
        singles = m.filter(pl.col("strategy").str.starts_with("single:")).sort("rmse")
        ens = m.filter(~pl.col("strategy").str.starts_with("single:")).sort("rmse")
        ref = singles["strategy"][0]
        choice = [(ref, f"Best single: {ref[7:].replace(':rf', '')}"), (ens["strategy"][0], f"Best ensemble: {NAMES.get(ens['strategy'][0], ens['strategy'][0])}"),
                  ("mean", NAMES["mean"])]
        cols = []
        for j, (name, title) in enumerate(choice):
            col = name.replace(":", "_")
            ax = axes[i, j]
            cols.append(hexbin_panel(ax, p["real"].to_numpy(), p[col].to_numpy(), unit, VIS["hexbin_gridsize"]))
            ax.set_title(f"{TARGET_LABELS.get(target, target)}: {title}" if j == 0 else title, fontsize=S(6.2))
        share_color_limits(cols)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
