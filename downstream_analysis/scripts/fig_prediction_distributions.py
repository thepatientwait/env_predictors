"""Density of measured and predicted labels (each normalised separately) for all samples and by domain."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.loaders import load_top_predictions
from common.naming import (DOMAIN_ORDER, REAL_PRED_COLORS, SOURCE_NAMES, TARGET_LABELS, TARGET_UNITS,
                           feature_label)
from common.plotting import apply_style, fig_width, panel_labels, save_figure
from common.tables import write_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = [p for p in snakemake.output if p.rsplit(".", 1)[-1] in ("pdf", "svg", "png")]
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
STEM = snakemake.params["stem"]

ROWS = ["All"] + DOMAIN_ORDER


def main():
    apply_style(STYLE)
    df = load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                              snakemake.input["metadata"]).with_columns(
        pl.col("real_or_pred").replace(SOURCE_NAMES).alias("source"))

    fig, axes = plt.subplots(len(ROWS), len(TARGETS), figsize=(fig_width(VIS), 1.35 * len(ROWS) + 0.6),
                             sharex="col", sharey=False, squeeze=False)
    summary = []
    for j, target in enumerate(TARGETS):
        t = df.filter(pl.col("target") == target)
        bins = np.linspace(t["value"].min(), t["value"].max(), VIS["label_hist_bins"] + 1)
        for i, row in enumerate(ROWS):
            ax = axes[i, j]
            sub = t if row == "All" else t.filter(pl.col("domain") == row)
            data = [sub.filter(pl.col("source") == s)["value"].to_numpy() for s in ("Measured", "Predicted")]
            for vals, (name, color) in zip(data, REAL_PRED_COLORS.items()):
                if len(vals):
                    ax.hist(vals, bins=bins, density=True, color=color, alpha=0.45, label=name, linewidth=0)
                    ax.hist(vals, bins=bins, density=True, histtype="step", color=color, linewidth=1.0)
            ax.text(0.97, 0.95, f"$n$ = {len(data[0])} measured\n{len(data[1])} predicted",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6)
            if j == 0:
                ax.set_ylabel(f"{row}\nDensity")
            if i == 0:
                ax.set_title(f"{TARGET_LABELS.get(target, target)}: {feature_label(t['feature_type'][0], t['sub_type'][0])}")
            if i == len(ROWS) - 1:
                ax.set_xlabel(TARGET_UNITS.get(target, target))
            for src, vals in zip(("Measured", "Predicted"), data):
                summary.append({
                    "Target": TARGET_LABELS.get(target, target), "Domain": row, "Source": src,
                    "n": len(vals),
                    "Mean": float(np.mean(vals)) if len(vals) else None,
                    "SD": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    "Median": float(np.median(vals)) if len(vals) else None,
                })
    axes[0, -1].legend(title="Source", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])

    write_table(pl.DataFrame(summary), STEM,
                "Measured and predicted label summaries for the selected model of each target.",
                "tab:prediction_summary", digits=2)
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
