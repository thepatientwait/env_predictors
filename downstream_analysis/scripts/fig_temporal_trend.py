"""Mean measured and predicted label by sampling year, with sample counts."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

from common.loaders import load_top_predictions
from common.naming import REAL_PRED_COLORS, SOURCE_NAMES, TARGET_LABELS, TARGET_UNITS, feature_label
from common.plotting import apply_style, fig_width, panel_labels, save_figure
from common.tables import write_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = [p for p in snakemake.output if p.rsplit(".", 1)[-1] in ("pdf", "svg", "png")]
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
STEM = snakemake.params["stem"]
MIN_YEAR = int(VIS["min_year"])
MIN_N = int(VIS["min_samples_per_year"])


def main():
    apply_style(STYLE)
    df = load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                              snakemake.input["metadata"]).with_columns(
        pl.col("real_or_pred").replace(SOURCE_NAMES).alias("source"),
    ).drop_nulls("year").filter(pl.col("year") >= MIN_YEAR)

    yearly = (df.group_by("target", "source", "year")
                .agg(pl.len().alias("n"), pl.col("value").mean().alias("mean"),
                     pl.col("value").std().alias("sd"))
                .filter(pl.col("n") >= MIN_N)
                .with_columns((pl.col("sd") / pl.col("n").sqrt()).alias("sem"))
                .sort("target", "source", "year"))

    fig, axes = plt.subplots(2, len(TARGETS), figsize=(fig_width(VIS), 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)
    for j, target in enumerate(TARGETS):
        ax, ax_n = axes[0, j], axes[1, j]
        top = df.filter(pl.col("target") == target)
        for k, (source, color) in enumerate(REAL_PRED_COLORS.items()):
            y = yearly.filter((pl.col("target") == target) & (pl.col("source") == source))
            ax.errorbar(y["year"], y["mean"], yerr=1.96 * y["sem"].fill_null(0), color=color, marker="o", ms=3,
                        lw=1, capsize=1.5, label=source)
            ax_n.bar(y["year"] + (k - 0.5) * 0.4, y["n"], width=0.4, color=color, alpha=0.8)
            sub = df.filter((pl.col("target") == target) & (pl.col("source") == source))
            if sub.height > MIN_N and sub["year"].n_unique() > 2:
                fit = stats.linregress(sub["year"].to_numpy(), sub["value"].to_numpy())
                logger.info(f"{target} {source}: slope {fit.slope:.4f}/yr (p={fit.pvalue:.3g}, n={sub.height})")
        ax.set_title(f"{TARGET_LABELS.get(target, target)}: {feature_label(top['feature_type'][0], top['sub_type'][0])}")
        ax.set_ylabel(f"Mean ({TARGET_UNITS.get(target, target)})")
        ax_n.set_ylabel("Samples")
        ax_n.set_yscale("log")
        ax_n.set_xlabel("Year")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Source")
    panel_labels(axes[0])
    save_figure(fig, OUTPUTS, VIS["dpi"])

    table = yearly.with_columns(pl.col("target").replace(TARGET_LABELS).alias("Target")).select(
        "Target", pl.col("source").alias("Source"), pl.col("year").alias("Year"), pl.col("n").alias("n"),
        pl.col("mean").alias("Mean"), pl.col("sd").alias("SD"), pl.col("sem").alias("SEM"))
    write_table(table, STEM, f"Mean label by sampling year (years from {MIN_YEAR}, at least {MIN_N} samples).",
                "tab:temporal_trend", digits=2)
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
