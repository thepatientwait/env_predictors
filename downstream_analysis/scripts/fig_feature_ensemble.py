"""Feature-level ensembles: top-k features of every feature set concatenated into one model (see feature_ensemble.py).

Change in RMSE against the best single feature set (negative = better), 95 % cluster-bootstrap interval over bioprojects, for the
bioproject-grouped cross-validation (feature importances recomputed inside each fold) and for the train-to-test split.
Lower panels: RMSE of every variant in both schemes.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import TARGET_LABELS, TARGET_UNITS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
COLORS = {"cv": "#0072B2", "test": "#E69F00"}


def pretty(v):
    if v.startswith("single:"):
        return v[7:] + " (single set)"
    return {"all": "All selected features"}.get(v, f"Top {v[3:]} per set")


def main():
    apply_style(STYLE)
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 6.2)), squeeze=False, constrained_layout=True)
    for j, target in enumerate(TARGETS):
        unit = TARGET_UNITS.get(target, "")
        d = pl.read_csv(snakemake.input["deltas"][j]).filter(pl.col("stratum") == "all")
        m = pl.read_csv(snakemake.input["metrics"][j]).filter(pl.col("stratum") == "all")
        ref = d["reference"][0]
        order = d.filter(pl.col("scheme") == "cv").sort("d_rmse")["strategy"].to_list()
        pos = {v: i for i, v in enumerate(order + [ref])}
        ax = axes[0, j]
        for k, scheme in enumerate(("cv", "test")):
            s = d.filter(pl.col("scheme") == scheme)
            ax.errorbar(s["d_rmse"], [pos[v] + (k - 0.5) * 0.3 for v in s["strategy"]], xerr=[s["d_rmse"] - s["d_rmse_lo"], s["d_rmse_hi"] - s["d_rmse"]],
                        fmt="o", ms=S(3.5), color=tc(COLORS[scheme]), lw=S(1.0), capsize=0,
                        label="Grouped CV (train partition)" if scheme == "cv" else "Train $\\rightarrow$ test")
        ax.axvline(0, color=THEME["muted"], lw=0.8, ls="--")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([pretty(v) for v in order], fontsize=S(5.5))
        ax.invert_yaxis()
        ax.set_xlabel(f"$\\Delta$RMSE vs {pretty(ref)} ({unit})")
        ax.set_title(TARGET_LABELS.get(target, target))
        ax = axes[1, j]
        allv = [v for v in order + [ref]]
        for k, scheme in enumerate(("cv", "test")):
            s = m.filter(pl.col("scheme") == scheme)
            vals = [float(s.filter(pl.col("variant") == v)["rmse"][0]) if s.filter(pl.col("variant") == v).height else np.nan for v in allv]
            ax.bar(np.arange(len(allv)) + (k - 0.5) * 0.4, vals, width=0.38, color=tc(COLORS[scheme]))
        ax.set_xticks(range(len(allv)))
        ax.set_xticklabels([pretty(v).replace(" (single set)", "*") for v in allv], rotation=40, ha="right", rotation_mode="anchor", fontsize=S(5.2))
        ax.set_ylabel(f"RMSE ({unit})")
        ax.text(0.99, 0.97, "* single feature set", transform=ax.transAxes, ha="right", va="top", fontsize=S(5.2))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
