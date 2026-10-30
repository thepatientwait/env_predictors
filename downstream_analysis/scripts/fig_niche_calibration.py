"""How the expected offset between a species' lab optimum and where it is found was calibrated.

A  offset (realised median - measured optimum) against the optimum for the calibration species, with the single offset and the selected model
B  cross-validated error of the four offset models (family-grouped folds)
C  offset by phylum: raw median and the empirical-Bayes shrunk value (point size = calibration species)
D  species called as disagreeing by the original (single offset, no sampling error) and the calibrated rule
E  how strict is the calibrated rule? species flagged when one ingredient of the rule is changed or removed (log scale)
F  regression dilution: the offset against the MEASURED optimum (the fit used for the flags) and against the cross-validated PREDICTED optimum
   (what the offset is applied to for most species), with their fitted lines
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common import niche as N
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
NAMES = {"global": "Single offset", "phylum": "By phylum", "linear": "Linear in optimum", "linear_phylum": "Linear + phylum"}


def main():
    apply_style(STYLE)
    models = pl.read_csv(snakemake.input["models"])
    fit = pl.read_csv(snakemake.input["fit"]).row(0, named=True)
    ph = pl.read_csv(snakemake.input["phylum_offsets"])
    pts = pl.read_csv(snakemake.input["points"])
    comp = pl.read_csv(snakemake.input["comparison"])
    # panels E and F need the sensitivity / regression-dilution tables (inputs of rule definitions from 2026-10-30 on); older rules get A to D only
    extra = bool(snakemake.input.get("sensitivity")) and bool(snakemake.input.get("dilution_points"))
    if extra:
        sens = pl.read_csv(snakemake.input["sensitivity"])
        dil = pl.read_csv(snakemake.input["dilution"])
        dpts = pl.read_csv(snakemake.input["dilution_points"]).drop_nulls()

    fig, axes = plt.subplots(3 if extra else 2, 2, figsize=(fig_width(VIS), fig_height(VIS, 8.6 if extra else 6.0)), squeeze=False)

    ax = axes[0, 0]
    ax.scatter(pts["ogt"], pts["offset"], s=S(4), color=tc("#0072B2"), alpha=0.4, linewidths=0, label="Species with measured optimum")
    x, y = pts["ogt"].to_numpy(), pts["offset"].to_numpy()
    xs = np.linspace(float(x.min()), float(x.max()), 50)
    beta = N.huber_fit(np.c_[np.ones(len(x)), x], y)
    edges = [0, 20, 28, 36, 50, 100]
    mid, med_, lo_, hi_ = [], [], [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        m = (x >= a_) & (x < b_)
        if m.sum() >= 8:
            mid.append(np.median(x[m])); med_.append(np.median(y[m])); lo_.append(np.percentile(y[m], 25)); hi_.append(np.percentile(y[m], 75))
    ax.errorbar(mid, med_, yerr=[np.array(med_) - lo_, np.array(hi_) - med_], fmt="o-", ms=S(3), lw=1, color=tc("#E69F00"), capsize=2, label="Binned median (IQR)")
    ax.axhline(fit["global_median_offset"], color=THEME["muted"], lw=1, ls="--", label="Single offset")
    ax.plot(xs, beta[0] + beta[1] * xs, color=THEME["fit_line"], lw=1.2, label=f"Linear fit (slope {beta[1]:.2f})")
    ax.set_xlabel("Measured optimum growth temperature (\u00b0C)")
    ax.set_ylabel("Realised median $-$ optimum (\u00b0C)")
    ax.legend(fontsize=S(5.5), loc="lower left")

    ax = axes[0, 1]
    m = models.with_columns(pl.col("model").replace(NAMES).alias("label"))
    y = np.arange(m.height)[::-1]
    colors = [tc("#D55E00") if s else tc("#0072B2") for s in m["selected"]]
    ax.barh(y, m["cv_mae"], color=colors)
    for yi, v in zip(y, m["cv_mae"]):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=S(6), color=THEME["fg"])
    ax.set_yticks(y); ax.set_yticklabels(m["label"])
    ax.set_xlabel("Cross-validated mean absolute error of the offset (\u00b0C)")
    ax.set_xlim(0, float(m["cv_mae"].max()) * 1.18)

    ax = axes[1, 0]
    p = ph.filter(pl.col("n_cal") >= 3).sort("n_cal").tail(14)
    y = np.arange(p.height)
    ax.scatter(p["raw_median_offset"], y, s=np.clip(p["n_cal"].to_numpy(), 3, 150) * S(0.8), color=tc("#0072B2"), alpha=0.6, linewidths=0, label="Raw median")
    ax.scatter(p["shrunk_offset"], y, marker="D", s=S(14), color=tc("#D55E00"), label="Shrunk (selected model)", zorder=3)
    ax.axvline(fit["global_median_offset"], color=THEME["muted"], lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([f"{a} ({n})" for a, n in zip(p["phylum"], p["n_cal"])], fontsize=S(6))
    ax.set_xlabel("Offset by phylum (\u00b0C)")
    ax.legend(fontsize=S(6), loc="lower right")

    ax = axes[1, 1]
    c = comp.filter(pl.col("subset").is_in(["all", "colder", "warmer"]))
    x = np.arange(c.height)
    ax.bar(x, c["both"], color=tc("#009E73"), label="Both rules")
    ax.bar(x, c["legacy_only"], bottom=c["both"], color=tc("#E69F00"), label="Original rule only")
    ax.bar(x, c["new_only"], bottom=c["both"] + c["legacy_only"], color=tc("#CC79A7"), label="Calibrated rule only")
    ax.set_xticks(x); ax.set_xticklabels(["All", "Colder", "Warmer"][: c.height], fontsize=S(6))
    ax.set_ylabel("Species called as disagreeing")
    ax.legend(fontsize=S(6), loc="upper right")

    if extra:
        panels_e_f(axes[2, 0], axes[2, 1], sens, dil, dpts)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info("selected " + str(fit["model"]))


def panels_e_f(ax_e, ax_f, sens, dil, dpts):
    ax = ax_e
    s = sens.sort("n_flagged")
    y = np.arange(s.height)
    cols = [tc("#D55E00") if r == "current rule" else tc("#E69F00") if r == "legacy rule" else tc("#0072B2") for r in s["scenario"]]
    ax.barh(y, np.maximum(s["n_flagged"].to_numpy(), 0.8), color=cols)
    for yi, v in zip(y, s["n_flagged"]):
        ax.text(max(v, 0.8) * 1.15, yi, f"{v:,}", va="center", fontsize=S(5.5), color=THEME["fg"])
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels([t if len(t) < 44 else t[:41] + "..." for t in s["scenario"]], fontsize=S(5.2))
    ax.set_xlabel("Species flagged (log scale)")
    ax.set_xlim(0.8, float(s["n_flagged"].max()) * 8)

    ax = ax_f
    xm, xc, r = dpts["ogt_measured"].to_numpy(), dpts["ogt_cv"].to_numpy(), dpts["realised_q50"].to_numpy()
    ax.scatter(xm, r - xm, s=S(3), color=tc("#0072B2"), alpha=0.3, linewidths=0, label="vs measured optimum")
    ax.scatter(xc, r - xc, s=S(3), color=tc("#E69F00"), alpha=0.3, linewidths=0, label="vs cross-validated predicted optimum")
    xs = np.linspace(float(min(xm.min(), xc.min())), float(max(xm.max(), xc.max())), 50)
    for row, col in zip(dil.iter_rows(named=True), ("#0072B2", "#E69F00")):
        ax.plot(xs, row["intercept"] + row["slope"] * xs, color=tc(col), lw=1.4, label=f"fit slope {row['slope']:.2f}")
    ax.set_xlabel("Optimum growth temperature (\u00b0C)")
    ax.set_ylabel("Realised median $-$ optimum (\u00b0C)")
    ax.set_ylim(-45, 45)
    ax.legend(fontsize=S(5.2), loc="lower left")


if __name__ == "__main__":
    main()
