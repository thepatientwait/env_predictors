"""R2 on measured test samples when the model is trained on measured, measured+gridded or gridded labels."""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import add_labels
from common.naming import TARGET_LABELS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
EXPERIMENTS = [("measured_only", "Measured only", "#0072B2", "o"),
               ("measured_plus_gridded", "Measured + gridded", "#009E73", "s"),
               ("gridded_only", "Gridded only", "#E69F00", "^")]


def main():
    apply_style(STYLE)
    df = add_labels(pl.read_csv(snakemake.input["experiments"]))
    targets = [t for t in TARGETS if t in df["target"].unique().to_list()]
    fig, axes = plt.subplots(1, len(targets), figsize=(fig_width(VIS), fig_height(VIS, 3.0)), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, target in zip(axes, targets):
        sub = df.filter(pl.col("target") == target)
        order = (sub.filter(pl.col("experiment") == "measured_only").sort("r2", descending=True)["feature_label"].to_list())
        for k, (name, label, color, marker) in enumerate(EXPERIMENTS):
            s = sub.filter(pl.col("experiment") == name)
            ax.scatter([order.index(l) + (k - 1) * 0.2 for l in s["feature_label"]], s["r2"], color=tc(color),
                       marker=marker, s=S(18), label=label, zorder=3)
        ax.axhline(0, color=THEME["muted"], lw=0.5, zorder=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_title(TARGET_LABELS.get(target, target))
    axes[0].set_ylabel("$R^2$ on measured test samples")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])


if __name__ == "__main__":
    main()
