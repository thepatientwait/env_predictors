"""Heat map of the strongest, domain-consistent trait-environment correlations."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import TARGET_LABELS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
TOP = int(snakemake.params["top_n"])


def main():
    apply_style(STYLE)
    c = pl.read_csv(snakemake.input["correlations"])
    wide = c.pivot(on="domain", index=["table", "feature", "target"], values="rho")
    both = wide.drop_nulls(["marine", "terrestrial"]).with_columns(
        (pl.col("marine").sign() == pl.col("terrestrial").sign()).alias("consistent"),
        pl.min_horizontal(pl.col("marine").abs(), pl.col("terrestrial").abs()).alias("min_abs"))
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 3.6)), squeeze=False)
    for ax, t in zip(axes[0], TARGETS):
        sel = both.filter((pl.col("target") == t) & pl.col("consistent")).sort("min_abs", descending=True).head(TOP)
        mat = sel.select("marine", "terrestrial").to_numpy()
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Marine", "Terrestrial"])
        ax.set_yticks(range(sel.height)); ax.set_yticklabels([f.replace("~all", "") for f in sel["feature"]], fontsize=S(5.5))
        for i in range(mat.shape[0]):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=S(5), color="black")
        ax.set_title(TARGET_LABELS.get(t, t))
        ax.grid(False)
    fig.colorbar(im, ax=list(axes[0]), shrink=0.6, label="Spearman $\\rho$ with measured label")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])


if __name__ == "__main__":
    main()
