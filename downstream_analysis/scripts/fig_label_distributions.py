"""Distribution of the labels used for modelling, stacked by domain (all / train / test)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import DOMAIN_COLORS, DOMAIN_NAMES, DOMAIN_ORDER, TARGET_LABELS, TARGET_UNITS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

METADATA = snakemake.input["metadata"]
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])

ROWS = [("All", None), ("Train", "train"), ("Test", "test")]


def main():
    apply_style(STYLE)
    cols = ["domain"] + [c for t in TARGETS for c in (f"label~{t}", f"label~{t}_partition")]
    meta = pl.read_csv(METADATA, infer_schema_length=10000).select(cols).with_columns(
        pl.col("domain").replace_strict(DOMAIN_NAMES, default="Ambiguous"))

    fig, axes = plt.subplots(len(ROWS), len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 5.2)), sharex="col", sharey="row", squeeze=False)
    for j, target in enumerate(TARGETS):
        labelled = meta.filter(pl.col(f"label~{target}").is_not_null())
        values = labelled[f"label~{target}"].to_numpy()
        bins = np.linspace(values.min(), values.max(), VIS["label_hist_bins"] + 1)
        for i, (row_label, partition) in enumerate(ROWS):
            ax = axes[i, j]
            sub = labelled if partition is None else labelled.filter(pl.col(f"label~{target}_partition") == partition)
            data = [sub.filter(pl.col("domain") == d)[f"label~{target}"].to_numpy() for d in DOMAIN_ORDER]
            ax.hist(data, bins=bins, stacked=True, color=[tc(DOMAIN_COLORS[d]) for d in DOMAIN_ORDER],
                    label=DOMAIN_ORDER, edgecolor=THEME["bg"], linewidth=0.3)
            ax.text(0.97, 0.95, f"$n$ = {sub.height}", transform=ax.transAxes, ha="right", va="top")
            if j == 0:
                ax.set_ylabel(f"{row_label}\nSamples")
            if i == 0:
                ax.set_title(TARGET_LABELS.get(target, target))
            if i == len(ROWS) - 1:
                ax.set_xlabel(TARGET_UNITS.get(target, target))
            logger.info(f"{target} {row_label}: n={sub.height}")
    axes[0, -1].legend(title="Domain", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])


if __name__ == "__main__":
    main()
