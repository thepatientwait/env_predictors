"""Where do the selected models fail? Leave-one-bioproject-out residuals of each target's top model vs
domain, latitude, depth and sampling year (bias = median residual; MAE)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import DOMAIN_NAMES, DOMAIN_ORDER, TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from common.naming import DOMAIN_COLORS
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
FACTOR = snakemake.params["factor"]
KEYS = lambda c: (c["feature_type"], c["sub_type"], c["target"], c["model"], c["group_factor"])
LOGO = {KEYS(c): p for c, p in zip(snakemake.params["logo_combos"], snakemake.input["logo_predictions"])}

BINS = {
    "abs_lat": ("Absolute latitude (\u00b0)", [0, 15, 30, 45, 60, 90]),
    "depth_m": ("Depth (m)", [0, 5, 20, 100, 1000, 12000]),
    "year": ("Sampling year", [1990, 2010, 2014, 2018, 2022, 2025]),
}


def main():
    apply_style(STYLE)
    top = pl.read_csv(snakemake.input["top_models"])
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select("acc", "domain", "latitude", "depth_m", "year").with_columns(
        pl.when(pl.col("latitude").abs() > 90).then(None).otherwise(pl.col("latitude").abs()).alias("abs_lat"),
        pl.col("domain").replace_strict(DOMAIN_NAMES, default="Ambiguous"))
    fig, axes = plt.subplots(len(TARGETS), 4, figsize=(fig_width(VIS), fig_height(VIS, 1.9 * len(TARGETS) + 0.5)), squeeze=False)
    for i, target in enumerate(TARGETS):
        row = top.filter(pl.col("target") == target).row(0, named=True)
        df = pl.read_csv(LOGO[(row["feature_type"], row["sub_type"], target, row["model"], FACTOR)]).drop_nulls(["real", "pred"]).join(meta, on="acc", how="left")
        df = df.with_columns((pl.col("pred") - pl.col("real")).alias("resid"))
        ax = axes[i, 0]
        for k, d in enumerate(DOMAIN_ORDER):
            r = df.filter(pl.col("domain") == d)["resid"].to_numpy()
            if len(r) > 5:
                ax.boxplot(r, positions=[k], widths=0.6, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=tc(DOMAIN_COLORS[d]), alpha=0.6), medianprops=dict(color=THEME["fg"]))
        ax.set_xticks(range(3)); ax.set_xticklabels(DOMAIN_ORDER, fontsize=S(5.5))
        ax.axhline(0, color=THEME["muted"], lw=0.5)
        ax.set_ylabel(f"{TARGET_LABELS.get(target, target)}: prediction $-$ measured\n({TARGET_UNITS.get(target, '')})")
        if i == 0:
            ax.set_title("Domain")
        for j, (col, (label, edges)) in enumerate(BINS.items(), start=1):
            ax = axes[i, j]
            br = edges[1:-1]
            names = [f"<{br[0]}"] + [f"{a}\u2013{b}" for a, b in zip(br[:-1], br[1:])] + [f">{br[-1]}"]
            d = df.drop_nulls(col).with_columns(pl.col(col).cut(br, labels=names, left_closed=True).cast(pl.Utf8).alias("bin"))
            g = d.group_by("bin").agg(pl.col("resid").median().alias("med"), pl.col("resid").quantile(0.25).alias("lo"),
                                      pl.col("resid").quantile(0.75).alias("hi"), pl.len().alias("n"))
            g = g.with_columns(pl.col("bin").replace_strict({n: i for i, n in enumerate(names)}).alias("_o")).sort("_o")
            g = g.filter(pl.col("n") >= 10)
            x = np.arange(g.height)
            ax.errorbar(x, g["med"], yerr=[g["med"] - g["lo"], g["hi"] - g["med"]], fmt="o", ms=S(3.5), color=tc("#0072B2"), capsize=S(1.5), lw=S(0.8))
            ax.set_xticks(x); ax.set_xticklabels(g["bin"].to_list(), rotation=40, ha="right", fontsize=S(5))
            ax.axhline(0, color=THEME["muted"], lw=0.5)
            ax.set_xlabel(label if i == len(TARGETS) - 1 else "")
            if i == 0:
                ax.set_title(label)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
