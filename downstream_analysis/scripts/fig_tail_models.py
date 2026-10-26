"""Tail-aware training variants (oxygen), nested leave-one-bioproject-out (see tail_models.py).

A  mean error (prediction - truth) per label stratum: the tail is over-predicted by the plain model; do the variants reduce that?
B  mean absolute error per label stratum
C  change in RMSE against the plain refit (negative = better) with a 95 % cluster-bootstrap interval, overall and in the tail stratum
D  measured vs predicted for the plain refit, E for the variant with the lowest tail MAE (grey line = 1:1, vertical = tail threshold)
F where the tail samples come from (bioprojects with most tail samples) and how much the tail error depends on the study being held out
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.naming import TARGET_LABELS, TARGET_UNITS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, hexbin_panel, panel_labels, save_figure, share_color_limits, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
TAIL = snakemake.params["tail_threshold"]
NAMES = {"base": "Plain refit", "inv_g0.5": "Inverse density ($\\gamma$=0.5)", "inv_g1": "Inverse density ($\\gamma$=1)",
         "lds": "Label smoothing weights", "two_stage": "Two-stage (tail classifier)", "hgb_base": "Gradient boosting",
         "hgb_inv": "Gradient boosting, weighted", "base_calib": "Plain + isotonic correction"}
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#999999", "#000000"]


def order_strata(strata):
    """'<a' first, then ranges 'a-b' by lower edge, then '>=b'."""
    def key(s):
        if s.startswith("<"):
            return (0, float(s[1:]))
        if s.startswith(">="):
            return (2, float(s[2:]))
        return (1, float(s.split("-")[0]))
    return sorted(strata, key=key)


def main():
    apply_style(STYLE)
    t = TARGETS[0]
    unit = TARGET_UNITS.get(t, "")
    m = pl.read_csv(snakemake.input["metrics"][0])
    d = pl.read_csv(snakemake.input["deltas"][0])
    pred = pl.read_csv(snakemake.input["predictions"][0])
    strata = order_strata([s for s in m["stratum"].unique().to_list() if s != "all"])
    variants = [v for v in NAMES if v in m["variant"].unique().to_list()]
    color = dict(zip(variants, PALETTE))
    fig = plt.figure(figsize=(fig_width(VIS), fig_height(VIS, 6.6)), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
    axD, axE = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axF = fig.add_subplot(gs[1, 2])

    w = 0.8 / len(variants)
    ns = [int(m.filter((pl.col("variant") == "base") & (pl.col("stratum") == s))["n"][0]) for s in strata]
    for ax, col, lab in ((axA, "bias", "Mean error, prediction $-$ truth"), (axB, "mae", "Mean absolute error")):
        for k, v in enumerate(variants):
            vals = [float(m.filter((pl.col("variant") == v) & (pl.col("stratum") == s))[col][0]) for s in strata]
            ax.bar(np.arange(len(strata)) + (k - (len(variants) - 1) / 2) * w, vals, width=w * 0.92, color=tc(color[v]), label=NAMES[v])
        ax.axhline(0, color=THEME["muted"], lw=0.8)
        ax.set_xticks(range(len(strata)))
        ax.set_xticklabels([f"{s}\n$n$={n}" for s, n in zip(strata, ns)], fontsize=S(5.5))
        ax.set_ylabel(f"{lab} ({unit})")
        ax.set_xlabel(f"{TARGET_LABELS.get(t, t)} stratum ({unit})")

    rows = [("all", "All samples"), (strata[0], f"Tail stratum ({strata[0]})")]
    ys, h = [], []
    for k, v in enumerate([v for v in variants if v != "base"]):
        for j, (s, name) in enumerate(rows):
            r = d.filter((pl.col("strategy") == v) & (pl.col("stratum") == s))
            if r.height == 0:
                continue
            y = k + (j - 0.5) * 0.3
            axC.errorbar([float(r["d_rmse"][0])], [y], xerr=[[float(r["d_rmse"][0] - r["d_rmse_lo"][0])], [float(r["d_rmse_hi"][0] - r["d_rmse"][0])]],
                         fmt="o" if j == 0 else "s", ms=S(3.5), color=tc(color[v]), lw=S(1.0), capsize=0)
    others = [v for v in variants if v != "base"]
    axC.set_yticks(range(len(others)))
    axC.set_yticklabels([NAMES[v] for v in others], fontsize=S(5.5))
    axC.invert_yaxis()
    axC.axvline(0, color=THEME["muted"], lw=0.8, ls="--")
    axC.set_xlabel(f"$\\Delta$RMSE vs plain refit ({unit})")
    axC.set_title(f"circles: all samples; squares: tail stratum {strata[0]}", fontsize=S(5.8))

    tail_mae = {v: float(m.filter((pl.col("variant") == v) & (pl.col("stratum") == strata[0]))["mae"][0]) for v in variants}
    best = min((v for v in variants if v != "base"), key=tail_mae.get)
    cols = []
    for ax, v, letter in ((axD, "base", None), (axE, best, None)):
        cols.append(hexbin_panel(ax, pred["y"].to_numpy(), pred[v].to_numpy(), unit, VIS["hexbin_gridsize"]))
        ax.axvline(float(TAIL), color=tc("#D55E00"), lw=0.8, ls=":")
        ax.set_title(NAMES[v], fontsize=S(6.5))
    share_color_limits(cols)

    # F: composition of the tail and the study effect
    ptail = pred.filter(pl.col("y") < float(TAIL))
    per = ptail.group_by("bioproject").len().sort("len", descending=True)
    top = per.head(5)
    other = int(per["len"].sum() - top["len"].sum())
    labels = [b for b in top["bioproject"]] + (["other"] if other else [])
    counts = list(top["len"]) + ([other] if other else [])
    axF.bar(range(len(counts)), counts, color=tc("#0072B2"))
    for i, c in enumerate(counts):
        axF.text(i, c, f"{100 * c / ptail.height:.0f}%", ha="center", va="bottom", fontsize=S(5.5))
    axF.set_xticks(range(len(counts)))
    axF.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=S(5.2))
    axF.set_ylabel(f"Samples below {TAIL:g} {unit}")
    cv = pl.read_csv(snakemake.input["cv"][0]).filter(pl.col("real") < float(TAIL))
    mae_in = float((cv["real"] - cv["pred"]).abs().mean())
    mae_out = float((ptail["y"] - ptail["base"]).abs().mean())
    axF.text(0.98, 0.95, f"tail MAE ({unit})\nstudy held out: {mae_out:.0f}\nstudy in training: {mae_in:.0f}", transform=axF.transAxes,
             ha="right", va="top", fontsize=S(5.8), bbox=dict(boxstyle="round,pad=0.25", fc=THEME["bg"], ec="none", alpha=0.8))
    axF.set_ylim(0, max(counts) * 1.25)
    h, l = axA.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=S(5.5), frameon=False)
    panel_labels(np.array([[axA, axB, axC], [axD, axE, axF]]))
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"saved; best tail variant {best}")


if __name__ == "__main__":
    main()
