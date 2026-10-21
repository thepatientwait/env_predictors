"""Absolute latitude vs measured / predicted label, with rank and linear correlations."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

from common.loaders import load_top_predictions
from common.naming import DOMAIN_COLORS, DOMAIN_ORDER, SOURCE_NAMES, TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import apply_style, fig_width, panel_labels, save_figure
from common.tables import write_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = [p for p in snakemake.output if p.rsplit(".", 1)[-1] in ("pdf", "svg", "png")]
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
STEM = snakemake.params["stem"]
STATS = snakemake.params["stats"]
SOURCES = ["Measured", "Predicted"]
MIN_N = 10


def correlation_rows(t, target):
    rows = []
    for domain in ["All"] + DOMAIN_ORDER:
        for source in SOURCES:
            sub = t.filter(pl.col("source") == source)
            if domain != "All":
                sub = sub.filter(pl.col("domain") == domain)
            n = sub.height
            row = {"Target": TARGET_LABELS.get(target, target), "Domain": domain, "Source": source, "n": n,
                   "Spearman rho": None, "Spearman p": None, "Pearson r": None, "Pearson p": None}
            if n >= MIN_N:
                x, y = sub["abs_lat"].to_numpy(), sub["value"].to_numpy()
                rho, p_rho = stats.spearmanr(x, y)
                r, p_r = stats.pearsonr(x, y)
                row.update({"Spearman rho": float(rho), "Spearman p": float(p_rho),
                            "Pearson r": float(r), "Pearson p": float(p_r)})
            rows.append(row)
    return rows


def main():
    apply_style(STYLE)
    df = load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                              snakemake.input["metadata"]).with_columns(
        pl.col("real_or_pred").replace(SOURCE_NAMES).alias("source"),
        pl.col("latitude").abs().alias("abs_lat"),
    ).drop_nulls("abs_lat")

    fig, axes = plt.subplots(len(SOURCES), len(TARGETS), figsize=(fig_width(VIS), 4.4),
                             sharex=True, sharey="col", squeeze=False)
    rows = []
    for j, target in enumerate(TARGETS):
        t = df.filter(pl.col("target") == target)
        rows += correlation_rows(t, target)
        for i, source in enumerate(SOURCES):
            ax = axes[i, j]
            sub = t.filter(pl.col("source") == source)
            for domain in DOMAIN_ORDER:
                d = sub.filter(pl.col("domain") == domain)
                ax.scatter(d["abs_lat"], d["value"], s=3, alpha=0.35, linewidths=0, rasterized=True,
                           color=DOMAIN_COLORS[domain], label=domain)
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

    write_table(pl.DataFrame(rows), STEM,
                "Correlation of absolute latitude with measured and predicted labels.",
                "tab:latitude_stats", digits=3)
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
