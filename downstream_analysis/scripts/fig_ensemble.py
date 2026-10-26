"""Ensembles versus the best single member.

Top: change in RMSE relative to the best single model (negative = better) with a 95 % cluster-bootstrap interval over bioprojects, for
the nested leave-one-bioproject-out evaluation and for the test partition. Bottom: mean signed error (bias) within label strata, nested
leave-one-bioproject-out (only for targets with strata, i.e. where the label distribution has a tail that matters).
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
COLORS = {"lobo": "#0072B2", "test": "#E69F00"}
NAMES = {"mean": "Mean", "median": "Median", "invmse": "Inverse-MSE weights", "greedy": "Greedy selection", "stack": "Stacking",
         "stack_domain": "Stacking per domain"}


def pretty(s):
    return NAMES.get(s, s.replace("single:", "").replace(":rf", "").replace(":", " "))


def main():
    apply_style(STYLE)
    has_strata = [t for t in TARGETS if pl.read_csv(snakemake.input["metrics"][TARGETS.index(t)])["stratum"].n_unique() > 1]
    nrows = 2 if has_strata else 1
    fig, axes = plt.subplots(nrows, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 3.2 * nrows + 0.8)), squeeze=False, constrained_layout=True)
    for j, target in enumerate(TARGETS):
        unit = TARGET_UNITS.get(target, "")
        d = pl.read_csv(snakemake.input["deltas"][j]).filter(pl.col("stratum") == "all")
        ref = d["reference"][0]
        order = d.filter(pl.col("scheme") == "lobo").sort("d_rmse")["strategy"].to_list()
        ax = axes[0, j]
        y = np.arange(len(order))
        for k, scheme in enumerate(("lobo", "test")):
            s = d.filter(pl.col("scheme") == scheme)
            s = s.join(pl.DataFrame({"strategy": order, "pos": y}), on="strategy").sort("pos")
            off = (k - 0.5) * 0.3
            ax.errorbar(s["d_rmse"], s["pos"] + off, xerr=[s["d_rmse"] - s["d_rmse_lo"], s["d_rmse_hi"] - s["d_rmse"]], fmt="o", ms=S(3.5),
                        color=tc(COLORS[scheme]), lw=S(1.0), capsize=0, label="Nested leave-one-bioproject-out" if scheme == "lobo" else "Test partition")
        ax.axvline(0, color=THEME["muted"], lw=0.8, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([pretty(o) for o in order], fontsize=S(5.5))
        ax.invert_yaxis()
        ax.set_xlabel(f"$\\Delta$RMSE vs {pretty(ref)} ({unit})")
        ax.set_title(f"{TARGET_LABELS.get(target, target)}")
        if target in has_strata:
            m = pl.read_csv(snakemake.input["metrics"][j]).filter(pl.col("scheme") == "lobo")
            strata = [s for s in m["stratum"].unique().to_list() if s != "all"]
            strata.sort(key=lambda s: (0, float(s[1:])) if s.startswith("<") else ((2, float(s[2:])) if s.startswith(">=") else (1, float(s.split("-")[0]))))
            show = [ref] + [o for o in ("mean", "greedy", "stack") if o in m["strategy"].unique().to_list()]
            ax = axes[1, j]
            w = 0.8 / len(show)
            for k, strat in enumerate(show):
                vals = [float(m.filter((pl.col("strategy") == strat) & (pl.col("stratum") == s))["bias"][0]) for s in strata]
                ax.bar(np.arange(len(strata)) + (k - (len(show) - 1) / 2) * w, vals, width=w * 0.92, label=pretty(strat), color=tc(["#0072B2", "#999999", "#009E73", "#D55E00"][k % 4]))
            ns = [int(m.filter((pl.col("strategy") == ref) & (pl.col("stratum") == s))["n"][0]) for s in strata]
            ax.set_xticks(range(len(strata)))
            ax.set_xticklabels([f"{s}\n$n$={n}" for s, n in zip(strata, ns)], fontsize=S(5.5))
            ax.axhline(0, color=THEME["muted"], lw=0.8)
            ax.set_ylabel(f"Mean error, prediction $-$ truth ({unit})")
            ax.set_xlabel(f"{TARGET_LABELS.get(target, target)} stratum ({unit})")
            ax.legend(fontsize=S(5.5), frameon=False)
        elif nrows == 2:
            axes[1, j].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=S(5.5), frameon=False)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("saved")


if __name__ == "__main__":
    main()
