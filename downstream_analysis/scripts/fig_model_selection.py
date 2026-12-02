"""Train-CV, test, LOGO and final R2 for each feature set, one panel per target."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.loaders import add_labels, drop_diverged
from common.naming import MODEL_LABELS, MODEL_MARKERS, SCORE_COLORS, TARGET_LABELS
from common.plotting import S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

BEST = snakemake.input["best_strategy"]
OUTPUTS = list(snakemake.output)
STYLE = snakemake.params["style"]
VIS = snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])

SERIES = [("Train CV", "cv_r2", -0.3), ("Test", "test_r2", -0.1), ("LOGO", "logo_r2", 0.1), ("Final", "score", 0.3)]


def main():
    theme = apply_style(STYLE)
    best = drop_diverged(add_labels(pl.read_csv(BEST)), ["cv_r2", "test_r2", "logo_r2"])
    models = best["model"].unique(maintain_order=True).to_list()

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 3.0)), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, target in zip(axes, TARGETS):
        sub = best.filter(pl.col("target") == target)
        order = (sub.group_by("feature_label").agg(pl.col("score").max())
                 .sort("score", descending=True)["feature_label"].to_list())
        for model in models:
            m = sub.filter(pl.col("model") == model)
            for name, col, offset in SERIES:
                x = [order.index(l) + offset for l in m["feature_label"]]
                y = m[col].to_numpy()
                yerr = None
                if name in ("Train CV", "Test"):
                    lo, hi = m[f"{col}_ci_low"].to_numpy(), m[f"{col}_ci_high"].to_numpy()
                    yerr = np.vstack([y - lo, hi - y])
                ax.errorbar(x, y, yerr=yerr, fmt=MODEL_MARKERS.get(model, "o"), color=tc(SCORE_COLORS[name]),
                            ms=S(4.2), elinewidth=S(0.8), capsize=S(1.5), mec=tc("white") if theme == "print" else "none",
                            mew=0.4, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.axhline(0, color="0.6" if theme == "print" else "#5b5b7b", lw=0.5, zorder=1)
        ax.set_title(TARGET_LABELS.get(target, target))
    axes[0].set_ylabel("$R^2$")
    panel_labels(axes)

    labels = {"Train CV": "Train (10-fold CV)", "Test": "Test (held out)", "LOGO": "LOGO (mean)", "Final": "Final score"}
    handles = [plt.Line2D([], [], marker="o", ls="", color=tc(SCORE_COLORS[n]), label=labels[n], ms=S(4.2)) for n, _, _ in SERIES]
    if len(models) > 1:
        handles += [plt.Line2D([], [], marker=MODEL_MARKERS.get(m, "o"), ls="", color="0.5",
                               label=MODEL_LABELS.get(m, m), ms=S(4.2)) for m in models]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved {OUTPUTS}")


if __name__ == "__main__":
    main()
