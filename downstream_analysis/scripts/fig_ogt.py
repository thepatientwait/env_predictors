"""Species-level temperature models: performance by validation scheme, and calibrated interval coverage."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm

from common.plotting import THEME, S, apply_style, density_cmap, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
SETS, TARGETS = list(snakemake.params["sets"]), list(snakemake.params["targets"])
LEVEL = float(snakemake.params["level"])
NAMES = {"ogt": "Optimum (Topt)", "tmin": "Tmin", "tmax": "Tmax"}
SCHEMES = ["random", "phylum", "family", "test"]
SCHEME_LABELS = ["Random\nCV", "Phylum\nCV", "Family\nCV", "genomeSPOT\ntest"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]


def main():
    apply_style(STYLE)
    perf = pl.concat([pl.read_csv(p) for p in snakemake.input["metrics"]])
    cov = pl.read_csv(snakemake.input["coverage"]).filter(pl.col("level") == LEVEL)
    fig, axes = plt.subplots(2, 3, figsize=(fig_width(VIS), fig_height(VIS, 5.2)), squeeze=False)
    for j, target in enumerate(TARGETS):
        ax = axes[0, j]
        for k, s in enumerate(SETS):
            r = perf.filter((pl.col("features") == s) & (pl.col("target") == target))
            vals = [r.filter(pl.col("scheme") == sc)["r2"].to_list() for sc in SCHEMES]
            xs = [i for i, v in enumerate(vals) if v]
            ax.plot(xs, [vals[i][0] for i in xs], marker="o", ms=S(3.5), lw=S(1), color=tc(COLORS[k % len(COLORS)]), label=s.replace("_", " + "))
        ax.set_xticks(range(len(SCHEMES))); ax.set_xticklabels(SCHEME_LABELS, fontsize=S(5.5))
        ax.set_title(NAMES.get(target, target)); ax.set_ylim(top=1.0)
        if j == 0:
            ax.set_ylabel("$R^2$")
            ax.legend(fontsize=S(5.5), loc="lower left")
        ax = axes[1, j]
        for k, s in enumerate(SETS):
            for scaled, marker in ((False, "o"), (True, "s")):
                c = cov.filter((pl.col("features") == s) & (pl.col("target") == target) & (pl.col("calibration") == "family_cv") & (pl.col("scaled") == scaled))
                if c.height:
                    ax.scatter(k + (0.15 if scaled else -0.15), c["coverage"][0], marker=marker, s=S(20), color=tc(COLORS[k % len(COLORS)]), zorder=3)
        ax.axhline(LEVEL, ls="--", color=THEME["muted"], lw=0.8)
        ax.set_ylim(0.80, 0.97)
        ax.set_xticks(range(len(SETS))); ax.set_xticklabels([s.replace("_", "+\n") for s in SETS], fontsize=S(5.5))
        ax.set_ylabel(f"Coverage of {int(LEVEL * 100)}% intervals\non genomeSPOT test" if j == 0 else "")
    axes[1, 0].scatter([], [], marker="o", color=THEME["fg"], s=S(14), label="Constant width")
    axes[1, 0].scatter([], [], marker="s", color=THEME["fg"], s=S(14), label="Scaled by tree spread")
    axes[1, 0].legend(fontsize=S(5.5), loc="lower left")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
