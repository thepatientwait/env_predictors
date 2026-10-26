"""Applicability domain, one row per target.

A  feature space: unlabelled samples as a grey density, labelled samples coloured by their label
B  |leave-one-bioproject-out error| against the distance to labelled samples from OTHER bioprojects (orange: 90 % error quantile
   per distance bin = interval half-width; dashed: tolerance for 'predicted well'; dotted: out-of-domain cut-off)
C  distribution of that distance for labelled samples (other bioprojects) and for unlabelled samples; AUC = how well a classifier
   separates labelled from unlabelled samples (0.5 = indistinguishable, 1 = fully separable)
D  share of unlabelled samples in each confidence class, overall and by environment domain; for targets with a support filter
   (oxygen) also for samples whose organism does / does not occur among the labelled samples ("All" is then the negative control)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common.naming import TARGET_LABELS, feature_label
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
CLASSES = ["confident", "borderline", "low", "out_of_domain"]
CLASS_COLORS = {"confident": "#009E73", "borderline": "#E69F00", "low": "#D55E00", "out_of_domain": "#CC79A7"}
CLASS_NAMES = {"confident": "Confident", "borderline": "Borderline", "low": "Low", "out_of_domain": "Out of domain"}
LAB_COLOR, UNL_COLOR, Q_COLOR = "#0072B2", "#CC79A7", "#D55E00"
DOMAINS = [("all", "All"), ("marine", "Marine"), ("terrestrial", "Terrestrial"), ("both", "Both")]
COLUMN_TITLES = ["Feature space", "Error vs distance", "Distance to labelled", "Unlabelled by class"]


def distance_axis(ax, values, log):
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))


def panel_title(ax, column, stat=None, lead=None):
    """Optional row label, column heading and optional statistic, one per line."""
    head = COLUMN_TITLES[column]
    ax.set_title("\n".join(t for t in (lead, head, stat) if t), fontsize=S(6.5), pad=4)


def main():
    apply_style(STYLE)
    top = pl.read_csv(snakemake.input["top_models"])
    n = len(TARGETS)
    fig, axes = plt.subplots(n, 4, figsize=(fig_width(VIS), fig_height(VIS, 2.9 * n + 1.0)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.1, 1, 1, 0.95]}, constrained_layout=True)
    for i, target in enumerate(TARGETS):
        d = pl.read_csv(snakemake.input["scores"][i])
        cal = pl.read_csv(snakemake.input["calibration"][i])
        pts = pl.read_csv(snakemake.input["points"][i])
        unl, lab = d.filter(~pl.col("labelled")), d.filter(pl.col("labelled"))
        row = top.filter(pl.col("target") == target).row(0, named=True)
        tol, ood = float(cal["tolerance"][0]), float(cal["ood_threshold"][0])
        rho, auc = float(cal["spearman_knn"][0]), float(cal["adv_auc"][0])
        both = np.r_[unl["knn_rel"].to_numpy(), pts["knn_rel"].to_numpy()]
        lo, hi = (float(v) for v in np.percentile(both, [0.5, 99.5]))
        log = hi / max(lo, 1e-2) > 30         # a long right tail (oxygen): log distance axis
        lo = max(lo, 1e-2)

        # A: feature space
        ax = axes[i, 0]
        lim = [np.percentile(d["pc1"], [1, 99]), np.percentile(d["pc2"], [1, 99])]
        ax.hexbin(unl["pc1"], unl["pc2"], gridsize=40, extent=(*lim[0], *lim[1]), bins="log", mincnt=1, linewidths=0,
                  cmap="Greys" if THEME["name"] == "print" else "Blues", alpha=0.85)
        vlo, vhi = np.percentile(lab["label"], [2, 98])
        sc = ax.scatter(lab["pc1"], lab["pc2"], c=lab["label"], cmap="viridis", vmin=vlo, vmax=vhi, s=S(4), linewidths=0,
                        alpha=0.9, rasterized=True)
        ax.set_xlim(lim[0]); ax.set_ylim(lim[1])
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        cb = fig.colorbar(sc, ax=ax, fraction=0.06, pad=0.02)
        cb.set_label(TARGET_LABELS.get(target, target), fontsize=S(6))
        cb.ax.tick_params(labelsize=S(5.5))
        panel_title(ax, 0, lead=f"{TARGET_LABELS.get(target, target)}: {feature_label(row['feature_type'], row['sub_type'])}")

        # B: error against distance
        ax = axes[i, 1]
        ax.scatter(pts["knn_rel"], pts["err"], s=S(2), alpha=0.3, color=tc(LAB_COLOR), linewidths=0, rasterized=True)
        edges = cal["upper"].to_numpy()[:-1]
        ax.step(np.r_[pts["knn_rel"].min(), edges, hi], np.r_[cal["q_abs_error"].to_numpy(), cal["q_abs_error"].to_numpy()[-1]],
                where="post", color=tc(Q_COLOR), lw=S(1.3))
        ax.axhline(tol, ls="--", color=THEME["muted"], lw=0.8)
        ax.axvline(ood, ls=":", color=tc(UNL_COLOR), lw=1.1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, float(np.percentile(pts["err"], 99.5)))
        distance_axis(ax, None, log)
        ax.set_xlabel("Relative kNN distance")
        ax.set_ylabel("|error| (leave-one-bioproject-out)")
        panel_title(ax, 1, f"Spearman $\\rho$ = {rho:.2f}")

        # C: distance distributions as shares per bin
        ax = axes[i, 2]
        bins = np.geomspace(lo, hi, 36) if log else np.linspace(0, hi, 36)
        for vals, color in ((pts["knn_rel"].to_numpy(), LAB_COLOR), (unl["knn_rel"].to_numpy(), UNL_COLOR)):
            ax.hist(vals, bins=bins, weights=np.full(len(vals), 1 / len(vals)), color=tc(color), alpha=0.6, linewidth=0)
        ax.axvline(ood, ls=":", color=tc(UNL_COLOR), lw=1.1)
        ax.set_xlim(bins[0], bins[-1])
        distance_axis(ax, None, log)
        ax.set_xlabel("Relative kNN distance")
        ax.set_ylabel("Share of samples per bin")
        panel_title(ax, 2, f"classifier AUC = {auc:.2f}")

        # D: class shares by domain
        ax = axes[i, 3]
        shown = []
        for key, label in DOMAINS:
            sub = unl if key == "all" else unl.filter(pl.col("domain") == key)
            if sub.height:
                shown.append((label, sub))
        if unl.filter(~pl.col("supported")).height:     # support filter: "All" is the negative control
            shown[0] = ("All\n(control)", shown[0][1])
            shown += [("Supported", unl.filter(pl.col("supported"))), ("Unsupported", unl.filter(~pl.col("supported")))]
        for y, (label, sub) in enumerate(shown):
            left = 0.0
            for cls in CLASSES:
                share = 100 * float((sub["domain_class"] == cls).mean())
                ax.barh(y, share, left=left, color=tc(CLASS_COLORS[cls]), height=0.7, linewidth=0)
                if share >= 7:
                    ax.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center", fontsize=S(5.5), color="white")
                left += share
        ax.set_yticks(range(len(shown)))
        ax.set_yticklabels([f"{l}\n$n$={s.height:,}" if "\n" not in l else f"{l}, $n$={s.height:,}" for l, s in shown], fontsize=S(5.5))
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of samples (%)")
        panel_title(ax, 3)

    handles = [Patch(facecolor=tc(LAB_COLOR), alpha=0.6, label="Labelled (other bioprojects)"),
               Patch(facecolor=tc(UNL_COLOR), alpha=0.6, label="Unlabelled"),
               Line2D([0], [0], color=tc(Q_COLOR), lw=S(1.3), label="90% error quantile per distance bin"),
               Line2D([0], [0], color=THEME["muted"], ls="--", lw=0.8, label="Tolerance ('predicted well')"),
               Line2D([0], [0], color=tc(UNL_COLOR), ls=":", lw=1.1, label="Out-of-domain cut-off")]
    handles += [Patch(facecolor=tc(CLASS_COLORS[c]), label=CLASS_NAMES[c]) for c in CLASSES]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
