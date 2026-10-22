"""Species-level temperature models in detail (best feature set): measured vs predicted hexbins for random CV,
family-grouped CV and the genomeSPOT test genomes, with the taxonomy-only baseline; residuals by phylum; importances."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.plotting import THEME, S, apply_style, fig_height, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
SET = snakemake.params["feature_set"]
NAMES = {"ogt": "Topt", "tmin": "Tmin", "tmax": "Tmax"}
SCHEMES = [("random", "Random CV"), ("family", "Family-grouped CV"), ("test", "genomeSPOT test")]
PRED = {t: pl.read_csv(p) for t, p in zip(TARGETS, snakemake.input["predictions"])}
IMP = {t: pl.read_csv(p) for t, p in zip(TARGETS, snakemake.input["importances"])}
BASE = pl.read_csv(snakemake.input["baselines"])
LABELS = pl.read_csv(snakemake.input["labels"]).select("acc", "phylum", "domain")


def shorten(f):
    f = f.replace("~all", "")
    return f if len(f) <= 30 else f[:27] + "..."


def main():
    apply_style(STYLE)
    fig = plt.figure(figsize=(fig_width(VIS), fig_height(VIS, 9.0)))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.15], width_ratios=[1, 1, 1, 0.04])
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(3)])
    cols = []
    for i, t in enumerate(TARGETS):
        for j, (scheme, label) in enumerate(SCHEMES):
            ax = axes[i, j]
            d = PRED[t].filter(pl.col("scheme") == scheme)
            if d.height == 0:
                ax.set_visible(False)
                continue
            cols.append(hexbin_panel(ax, d["real"].to_numpy(), d["pred"].to_numpy(), "\u00b0C", VIS["hexbin_gridsize"]))
            b = BASE.filter((pl.col("target") == t) & (pl.col("scheme") == scheme) & (pl.col("baseline") == "taxonomy_mean"))
            if b.height:
                ax.text(0.03, 0.97, f"taxonomy-only $R^2$ = {float(b['r2'][0]):.2f}", transform=ax.transAxes, va="top", fontsize=S(5.5))
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.annotate(NAMES[t], xy=(-0.45, 0.5), xycoords="axes fraction", rotation=90, va="center", fontweight="bold")
            if j > 0:
                ax.set_ylabel("")
            if i < 2:
                ax.set_xlabel("")
    share_color_limits(cols)
    fig.colorbar(cols[-1], cax=fig.add_subplot(gs[0:3, 3]), label="Genomes per bin")

    # residuals of family-grouped CV by phylum (Topt)
    ax = fig.add_subplot(gs[3, 0:2])
    r = PRED[TARGETS[0]].filter(pl.col("scheme") == "family").join(LABELS, on="acc", how="left").with_columns((pl.col("pred") - pl.col("real")).alias("res"))
    top = r.group_by("phylum").len().sort("len", descending=True).head(12)["phylum"].to_list()
    top = [p for p in top if p]
    data = [r.filter(pl.col("phylum") == p)["res"].to_numpy() for p in top]
    ax.boxplot(data, vert=False, showfliers=False, patch_artist=True, boxprops=dict(facecolor=tc("#0072B2"), alpha=0.6),
               medianprops=dict(color=THEME["fg"]))
    ax.set_yticks(range(1, len(top) + 1)); ax.set_yticklabels([f"{p.split('p__')[-1]} ($n$={len(d)})" for p, d in zip(top, data)], fontsize=S(5.5))
    ax.axvline(0, color=THEME["muted"], lw=0.5)
    ax.set_xlabel("Topt: prediction $-$ measured (\u00b0C), family-grouped CV")
    # importances
    ax = fig.add_subplot(gs[3, 2])
    imp = IMP[TARGETS[0]].head(12).sort("importance")
    ax.barh(range(imp.height), imp["importance"], color=tc("#E69F00"))
    ax.set_yticks(range(imp.height)); ax.set_yticklabels([shorten(f) for f in imp["feature"]], fontsize=S(5))
    ax.set_xlabel("Topt importance")
    panel_labels([*axes.ravel(), fig.axes[-2], fig.axes[-1]])
    fig.suptitle("Feature set: " + SET.replace("genome_spot", "GenomeSPOT").replace("nucleotide", "nucleotide").replace("_", " + "), fontsize=S(7))
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
