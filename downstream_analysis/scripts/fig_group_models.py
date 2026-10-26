"""Group-specific versus general models.

A  per group: change in RMSE of each variant relative to the general model (negative = better), 95 % cluster-bootstrap interval over
   bioprojects, grouped by factor (domain / biome / organism); the last row of each factor pools its groups
B  the same change for the specific model against the size of the group (number of labelled samples), one point per group: does
   specialising start to pay for large groups?
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import TARGET_LABELS, TARGET_UNITS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
VARIANTS = [("specific", "Specific", "#D55E00", "o"), ("indicator", "General + indicator", "#999999", "s"),
            ("feedforward", "Feed-forward", "#0072B2", "D"), ("residual", "Residual", "#009E73", "^"), ("shrink", "Shrinkage", "#CC79A7", "v")]


def short(s, n=26):
    return s if len(s) <= n else s[: n - 1] + "\u2026"


def main():
    apply_style(STYLE)
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 7.4)), squeeze=False, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, target in enumerate(TARGETS):
        unit = TARGET_UNITS.get(target, "")
        d = pl.read_csv(snakemake.input["deltas"][j]).filter(pl.col("stratum") == "all")
        m = pl.read_csv(snakemake.input["metrics"][j]).filter((pl.col("stratum") == "all") & (pl.col("variant") == "general"))
        rows = []
        for factor in d["factor"].unique(maintain_order=True).to_list():
            gs = [g for g in d.filter(pl.col("factor") == factor)["group"].unique(maintain_order=True).to_list() if g != "ALL"]
            for g in gs + ["ALL"]:
                rows.append((factor, g))
        ax = axes[0, j]
        y = np.arange(len(rows))
        for k, (var, name, color, marker) in enumerate(VARIANTS):
            xs, ys, lo, hi = [], [], [], []
            for yi, (factor, g) in enumerate(rows):
                r = d.filter((pl.col("factor") == factor) & (pl.col("group") == g) & (pl.col("strategy") == var))
                if r.height:
                    xs.append(float(r["d_rmse"][0])); ys.append(yi + (k - 2) * 0.13); lo.append(float(r["d_rmse"][0] - r["d_rmse_lo"][0])); hi.append(float(r["d_rmse_hi"][0] - r["d_rmse"][0]))
            ax.errorbar(xs, ys, xerr=[lo, hi], fmt=marker, ms=S(3), color=tc(color), lw=S(0.8), capsize=0, label=name)
        ax.axvline(0, color=THEME["muted"], lw=0.8, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{f}: {short(g)}" if g != "ALL" else f"{f}: all groups pooled" for f, g in rows], fontsize=S(5.2))
        for yi, (f, g) in enumerate(rows):
            if g == "ALL":
                ax.axhline(yi + 0.5, color=THEME["muted"], lw=0.4)
        ax.invert_yaxis()
        ax.set_xlabel(f"$\\Delta$RMSE vs general model ({unit})")
        ax.set_title(TARGET_LABELS.get(target, target))
        ax2 = axes[1, j]
        for factor, mk, col in zip(d["factor"].unique(maintain_order=True).to_list(), ["o", "s", "^"], ["#0072B2", "#E69F00", "#009E73"]):
            s = d.filter((pl.col("factor") == factor) & (pl.col("group") != "ALL") & (pl.col("strategy") == "specific"))
            s = s.join(m.select("factor", "group", pl.col("n_group").alias("n")), on=["factor", "group"], how="left")
            ax2.scatter(s["n"], s["d_rmse"], color=tc(col), marker=mk, s=S(16), label=factor, zorder=3)
        ax2.axhline(0, color=THEME["muted"], lw=0.8, ls="--")
        ax2.set_xscale("log")
        ax2.xaxis.set_minor_formatter(plt.NullFormatter())
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax2.set_xticks([t for t in (100, 200, 500, 1000, 2000) if ax2.get_xlim()[0] * 0.8 <= t <= ax2.get_xlim()[1] * 1.25])
        ax2.set_xlabel("Labelled samples in the group")
        ax2.set_ylabel(f"$\\Delta$RMSE, specific ({unit})")
        ax2.legend(fontsize=S(5.5), frameon=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
