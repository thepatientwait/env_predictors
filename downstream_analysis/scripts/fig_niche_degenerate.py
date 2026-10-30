"""Which models give degenerate predictions, and why? (decides the degenerate-share threshold of model selection)

A  degenerate share of every candidate model (feature set x target): unlabelled samples whose selected-feature row is empty or identical to
   >= `degenerate.min_samples` others. Excluded models (share > `degenerate.max_share`) are outlined.
B  degenerate against other predicted samples of the niche sample models: area under the curve (AUC) of community richness, diversity and
   selected-feature coverage (0.5 = no difference, 1 = degenerate samples always lower; total relative abundance: AUC < 0.5 = higher)
C  median number of species per sample, degenerate against other
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import FEATURE_LABELS, TARGET_LABELS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
DEG = snakemake.params["degenerate"]
TARGETS = list(snakemake.params["targets"])
METRIC_NAMES = {"n_species": "Species per sample", "shannon": "Shannon index", "total_relabund": "Total relative abundance",
                "selected_present": "Selected features present", "selected_abundance": "Selected-feature abundance"}
SLOT_COLORS = {"best": "#0072B2", "alt": "#D55E00"}


def main():
    apply_style(STYLE)
    scores = pl.read_csv(snakemake.input["scores"]).select("feature_type", "sub_type", "target", "degenerate_share").unique()
    diag = pl.read_csv(snakemake.input["diagnostic"])
    fig, axes = plt.subplots(1, 3, figsize=(fig_width(VIS), fig_height(VIS, 3.6)), squeeze=False)
    axes = axes[0]

    ax = axes[0]
    sets = scores.select("feature_type", "sub_type").unique().sort("feature_type", "sub_type")
    labels = [f"{FEATURE_LABELS.get(a, a)} {b if a == 'rank_relabund' else ''}".strip() for a, b in sets.iter_rows()]
    grid = np.full((sets.height, len(TARGETS)), np.nan)
    for i, (ft, st) in enumerate(sets.iter_rows()):
        for j, t in enumerate(TARGETS):
            v = scores.filter((pl.col("feature_type") == ft) & (pl.col("sub_type") == st) & (pl.col("target") == t))["degenerate_share"]
            if v.len():
                grid[i, j] = float(v[0])
    ax.imshow(grid * 100, aspect="auto", cmap="Oranges", vmin=0, vmax=max(float(np.nanmax(grid)) * 100, 1))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid[i, j]):
                bad = grid[i, j] > float(DEG["max_share"])
                ax.text(j, i, f"{grid[i, j] * 100:.1f}", ha="center", va="center", fontsize=S(5.5), color="black",
                        fontweight="bold" if bad else "normal")
                if bad:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=THEME["fg"], lw=1.2))
    ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels([TARGET_LABELS.get(t, t) for t in TARGETS], fontsize=S(6))
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=S(5.5))
    ax.set_title(f"Degenerate share (%); outlined: > {float(DEG['max_share']) * 100:g} %", fontsize=S(6))

    ax = axes[1]
    metrics = [m for m in METRIC_NAMES if m in diag["metric"].to_list()]
    y = np.arange(len(metrics))[::-1]
    for k, (slot, d) in enumerate(diag.group_by("slot", maintain_order=True)):
        slot = slot[0]
        vals = [float(d.filter(pl.col("metric") == m)["auc"][0]) if d.filter(pl.col("metric") == m).height else np.nan for m in metrics]
        label = f"{slot}: {d['feature_type'][0]}/{d['sub_type'][0]}"
        ax.scatter(vals, y + (k - 0.5) * 0.18, s=S(16), color=tc(SLOT_COLORS.get(slot, "#888888")), label=label, zorder=3)
    ax.axvline(0.5, color=THEME["muted"], lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([METRIC_NAMES[m] for m in metrics], fontsize=S(6))
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUC: degenerate lower than other samples")
    ax.legend(fontsize=S(5), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(axis="x", lw=0.3, alpha=0.5)

    ax = axes[2]
    d = diag.filter(pl.col("metric") == "n_species")
    x = np.arange(d.height)
    ax.bar(x - 0.19, d["median_degenerate"], 0.38, color=tc("#CC79A7"), label="Degenerate")
    ax.bar(x + 0.19, d["median_other"], 0.38, color=tc("#009E73"), label="Other")
    ax.set_xticks(x); ax.set_xticklabels(d["slot"], fontsize=S(6))
    ax.set_ylabel("Median species per sample")
    ax.legend(fontsize=S(6), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("degenerate-share figure written")


if __name__ == "__main__":
    main()
