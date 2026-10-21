"""Absolute latitude vs measured / predicted label, with rank and linear correlations."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

from common.loaders import load_top_predictions
from common.pred_stats import MIN_N
from common.naming import DOMAIN_COLORS, DOMAIN_ORDER, SOURCE_NAMES, TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
SOURCES = ["Measured", "Predicted"]


def main():
    apply_style(STYLE)
    df = load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                              snakemake.input["metadata"]).with_columns(
        pl.col("real_or_pred").replace(SOURCE_NAMES).alias("source"),
        pl.col("latitude").abs().alias("abs_lat"),
    ).drop_nulls("abs_lat")

    fig, axes = plt.subplots(len(SOURCES), len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 4.4)),
                             sharex=True, sharey="col", squeeze=False)
    for j, target in enumerate(TARGETS):
        t = df.filter(pl.col("target") == target)
        for i, source in enumerate(SOURCES):
            ax = axes[i, j]
            sub = t.filter(pl.col("source") == source)
            for domain in DOMAIN_ORDER:
                d = sub.filter(pl.col("domain") == domain)
                ax.scatter(d["abs_lat"], d["value"], s=S(3), alpha=0.35, linewidths=0, rasterized=True,
                           color=tc(DOMAIN_COLORS[domain]), label=domain)
            rho = stats.spearmanr(sub["abs_lat"], sub["value"])[0] if sub.height >= MIN_N else float("nan")
            ax.text(0.97, 0.95, f"{source}\n$n$ = {sub.height}, $\\rho$ = {rho:.2f}",
                    transform=ax.transAxes, ha="right", va="top")
            ax.set_ylabel(TARGET_UNITS.get(target, target))
            if i == 0:
                ax.set_title(f"{TARGET_LABELS.get(target, target)}: {feature_label(t['feature_type'][0], t['sub_type'][0])}")
            if i == len(SOURCES) - 1:
                ax.set_xlabel("Absolute latitude (\u00b0)")
    h, l = axes[0, 0].get_legend_handles_labels()
    leg = axes[0, -1].legend(h, l, title="Domain", loc="upper left", bbox_to_anchor=(1.02, 1.0), markerscale=3)
    for handle in leg.legend_handles:
        handle.set_alpha(1)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])

    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
