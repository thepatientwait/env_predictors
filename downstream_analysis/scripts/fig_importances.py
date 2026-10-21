"""Which features carry the signal, and is it stable across independent studies?

Left: importance of the top features in the leave-one-group-out model of each target's selected feature set.
Right: share of independent groups (models trained within a single group, 'LOGI') in which the feature is
among that group's top-10. A feature that is important everywhere is a robust signal; one that matters in
a single study is probably a batch / confounder effect.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import TARGET_LABELS, feature_label
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
TOP_N, TOP_K = int(snakemake.params["top_n"]), 10


def shorten(name):
    """Readable label: last taxonomic rank, trimmed compartment suffixes."""
    name = name.split(";")[-1].replace("~all", "")
    return name if len(name) <= 34 else name[:31] + "..."


def main():
    apply_style(STYLE)
    top = pl.read_csv(snakemake.input["top_models"])
    rows = [top.filter(pl.col("target") == t).row(0, named=True) for t in TARGETS]
    fig, axes = plt.subplots(len(TARGETS), 2, figsize=(fig_width(VIS), fig_height(VIS, 3.2 * len(TARGETS))),
                             gridspec_kw={"width_ratios": [3, 1.3]}, squeeze=False)
    out_rows = []
    for i, (row, logo_path, logi_path) in enumerate(zip(rows, snakemake.input["logo_importances"], snakemake.input["logi_importances"])):
        logo = pl.read_csv(logo_path).sort("importance", descending=True).head(TOP_N)
        logi = pl.read_csv(logi_path)
        n_groups = logi["group"].n_unique()
        ranks = logi.with_columns(pl.col("importance").rank("ordinal", descending=True).over("group").alias("rank"))
        stab = ranks.group_by("feature").agg((pl.col("rank") <= TOP_K).sum().alias("k"), pl.col("importance").mean().alias("logi_mean"))
        df = logo.join(stab, on="feature", how="left").with_columns((pl.col("k").fill_null(0) / n_groups).alias("share")).sort("importance")
        y = np.arange(df.height)
        ax, ax2 = axes[i]
        ax.barh(y, df["importance"], color=tc("#0072B2"))
        ax.set_yticks(y); ax.set_yticklabels([shorten(f) for f in df["feature"]], fontsize=S(5.5))
        ax.set_xlabel("Importance (leave-one-group-out model)")
        ax.set_title(f"{TARGET_LABELS.get(row['target'], row['target'])}: {feature_label(row['feature_type'], row['sub_type'])}")
        ax2.barh(y, df["share"], color=tc("#E69F00"))
        ax2.set_yticks(y); ax2.set_yticklabels([])
        ax2.set_xlim(0, 1)
        ax2.set_xlabel(f"Share of {n_groups} single-study models\nwith feature in top {TOP_K}")
        out_rows.append(df.with_columns(pl.lit(row["target"]).alias("target")))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
