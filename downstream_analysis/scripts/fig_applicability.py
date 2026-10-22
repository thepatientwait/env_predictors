"""Applicability domain: PCA (full labelled+unlabelled cloud), calibration, score distributions, map of confidence classes."""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm

from common.maps import draw_basemap, project
from common.naming import TARGET_LABELS, feature_label
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
CFG = snakemake.params["cfg"]
CLASS_COLORS = {"confident": "#009E73", "borderline": "#E69F00", "low": "#D55E00", "out_of_domain": "#CC79A7"}
CLASS_NAMES = {"confident": "Confident", "borderline": "Borderline", "low": "Low", "out_of_domain": "Out of domain"}


def main():
    apply_style(STYLE)
    top = pl.read_csv(snakemake.input["top_models"])
    fig, axes = plt.subplots(len(TARGETS), 4, figsize=(fig_width(VIS), fig_height(VIS, 2.6 * len(TARGETS) + 0.4)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 2.0]}, squeeze=False)
    for i, target in enumerate(TARGETS):
        d = pl.read_csv(snakemake.input["scores"][i])
        cal = pl.read_csv(snakemake.input["calibration"][i])
        pts = pl.read_csv(snakemake.input["points"][i])
        unl, lab = d.filter(~pl.col("labelled")), d.filter(pl.col("labelled"))
        row = top.filter(pl.col("target") == target).row(0, named=True)
        tol = float(cal["tolerance"][0])

        # 1) PCA: unlabelled as density, labelled coloured by the label
        ax = axes[i, 0]
        lim = [np.percentile(d["pc1"], [0.5, 99.5]), np.percentile(d["pc2"], [0.5, 99.5])]
        ax.hexbin(unl["pc1"], unl["pc2"], gridsize=45, extent=(*lim[0], *lim[1]), bins="log", cmap="Greys" if THEME["name"] == "print" else "Blues",
                  mincnt=1, linewidths=0, alpha=0.8)
        lo, hi = np.percentile(lab["label"], [2, 98])
        sc = ax.scatter(lab["pc1"], lab["pc2"], c=lab["label"], cmap="viridis", vmin=lo, vmax=hi, s=S(4), linewidths=0, alpha=0.9, rasterized=True)
        ax.set_xlim(lim[0]); ax.set_ylim(lim[1])
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_title(f"{TARGET_LABELS.get(target, target)}: {feature_label(row['feature_type'], row['sub_type'])}", fontsize=S(6.5))
        fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02, label="Label")

        # 2) calibration: |LOGO error| vs kNN score with bin quantiles and tolerance
        ax = axes[i, 1]
        ax.scatter(pts["knn_rel"], pts["err"], s=S(2), alpha=0.3, color=tc("#0072B2"), linewidths=0, rasterized=True)
        mids = [(max(l, pts["knn_rel"].min()) + min(u, pts["knn_rel"].max())) / 2 for l, u in zip(cal["lower"], cal["upper"])]
        ax.step(np.r_[pts["knn_rel"].min(), cal["upper"].to_numpy()[:-1], pts["knn_rel"].max()], np.r_[cal["q_abs_error"].to_numpy(), cal["q_abs_error"].to_numpy()[-1]],
                where="post", color=tc("#D55E00"), lw=S(1.2), label="90% quantile per bin")
        ax.axhline(tol, ls="--", color=THEME["muted"], lw=0.8)
        ax.axvline(float(cal["ood_threshold"][0]), ls=":", color=tc("#CC79A7"), lw=1)
        ax.set_xlabel("Distance to labelled samples\n(relative, other bioprojects)")
        ax.set_ylabel("|error| (leave-one-bioproject-out)")
        ax.set_ylim(0, np.percentile(pts["err"], 99.5))
        ax.text(0.97, 0.95, f"$\\rho$ = {float(cal['spearman_knn'][0]):.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=S(6))
        if i == 0:
            ax.legend(fontsize=S(5.5), loc="center right")

        # 3) distribution of scores, labelled vs unlabelled
        ax = axes[i, 2]
        top_x = np.percentile(d["knn_rel"], 99.5)
        bins = np.linspace(0, top_x, 40)
        ax.hist(lab["knn_rel"].clip(0, top_x), bins=bins, density=True, alpha=0.6, color=tc("#0072B2"), label="Labelled (other bioprojects)", linewidth=0)
        ax.hist(unl["knn_rel"].clip(0, top_x), bins=bins, density=True, alpha=0.6, color=tc("#CC79A7"), label="Unlabelled", linewidth=0)
        ax.axvline(float(cal["ood_threshold"][0]), ls=":", color=tc("#CC79A7"), lw=1)
        ax.set_xlabel("Relative kNN distance"); ax.set_ylabel("Density")
        ax.text(0.97, 0.95, f"adv. AUC = {float(cal['adv_auc'][0]):.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=S(6))
        if i == 0:
            ax.legend(fontsize=S(5.5), loc="center right")

        # 4) map of classes
        ax = axes[i, 3]
        draw_basemap(ax, snakemake.input["land"], land=THEME["land"], edge=THEME["land_edge"], grid=THEME["muted"])
        m = unl.drop_nulls(["latitude", "longitude"]).filter((pl.col("latitude").abs() <= 90) & (pl.col("longitude").abs() <= 180))
        for cls in ("confident", "borderline", "low", "out_of_domain"):
            s = m.filter(pl.col("domain_class") == cls)
            if s.height:
                x, y = project(s["longitude"], s["latitude"])
                ax.scatter(x, y, s=S(1.5), color=tc(CLASS_COLORS[cls]), linewidths=0, rasterized=True,
                           label=f"{CLASS_NAMES[cls]} ({(unl['domain_class'] == cls).mean():.0%})")
        ax.legend(fontsize=S(5.5), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, markerscale=3, frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
