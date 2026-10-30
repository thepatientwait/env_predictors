"""Which samples define the realised niche, and does the choice of sample model or filter matter?

A  samples left after each filter, for the best model and the alternative model (the top model of the other model group: taxonomy vs genome features)
B  species supported (>= min samples from >= min bioprojects) under each variant
C  agreement of each variant with independent information: the measured optimum of the species and the niche from measured sample labels only
D  niche median under the best model against the alternative model (strict filter): does circularity move the niche?
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm

from common.plotting import THEME, S, apply_style, density_cmap, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
FILTERS = ["none", "artefact", "strict"]
FILTER_NAMES = {"none": "None", "artefact": "No degenerate", "strict": "Strict"}
MODEL_COLORS = {"best": "#0072B2", "alt": "#D55E00"}
MODEL_SLOTS = ("best", "alt")


def main():
    apply_style(STYLE)
    funnel = pl.read_csv(snakemake.input["funnel"])
    models = {r["slot"]: r for r in pl.read_csv(snakemake.input["models"]).iter_rows(named=True)}
    MODEL_NAMES = {k: f"{k.capitalize()}: {m['feature_type']}/{m['sub_type']}" for k, m in models.items()}
    vs = pl.read_csv(snakemake.input["variant_summary"])
    calls = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000)
    cfg = snakemake.params["cfg"]
    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.0)), squeeze=False)

    ax = axes[0, 0]
    x = np.arange(len(FILTERS))
    for i, model in enumerate(MODEL_SLOTS):
        d = funnel.filter(pl.col("model") == model)
        n = [float(d.filter(pl.col("filter") == f)["n_samples"][0]) for f in FILTERS]
        ax.bar(x + (i - 0.5) * 0.38, n, 0.38, color=tc(MODEL_COLORS[model]), label=MODEL_NAMES[model])
    ax.set_xticks(x); ax.set_xticklabels([FILTER_NAMES[f] for f in FILTERS], fontsize=S(6))
    ax.set_ylabel("Samples")
    ax.legend(fontsize=S(5.5), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.2, columnspacing=0.8)

    ax = axes[0, 1]
    for i, model in enumerate(MODEL_SLOTS):
        d = vs.filter(pl.col("variant").str.starts_with(model + "_"))
        n = [float(d.filter(pl.col("variant") == f"{model}_{f}")["n_supported"][0]) if d.filter(pl.col("variant") == f"{model}_{f}").height else np.nan for f in FILTERS]
        ax.bar(x + (i - 0.5) * 0.38, n, 0.38, color=tc(MODEL_COLORS[model]))
    meas = vs.filter(pl.col("variant") == "measured")
    if meas.height:
        ax.axhline(float(meas["n_supported"][0]), color=THEME["muted"], ls=":", lw=1)
        ax.text(0.02, float(meas["n_supported"][0]), " measured labels only", fontsize=S(5.5), va="bottom", color=THEME["muted"], transform=ax.get_yaxis_transform())
    ax.set_xticks(x); ax.set_xticklabels([FILTER_NAMES[f] for f in FILTERS], fontsize=S(6))
    ax.set_ylabel(f"Supported species (>= {cfg['min_samples']} samples, >= {cfg['min_bioprojects']} studies)")

    ax = axes[1, 0]
    order = [f"{m}_{f}" for m in MODEL_SLOTS for f in FILTERS if f"{m}_{f}" in vs["variant"].to_list()]
    y = np.arange(len(order))[::-1]
    for col, label, marker, color in (("r_vs_measured_optimum", "vs measured optimum", "o", "#0072B2"), ("r_vs_measured_labels", "vs niche from measured labels", "s", "#009E73")):
        if col in vs.columns:
            vals = [float(vs.filter(pl.col("variant") == v)[col][0]) for v in order]
            ax.scatter(vals, y, marker=marker, s=S(14), color=tc(color), label=label, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=S(6))
    ax.set_xlabel("Pearson $r$ of the species' median")
    ax.legend(fontsize=S(5.5), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.grid(axis="x", lw=0.3, alpha=0.5)

    ax = axes[1, 1]
    d = calls.drop_nulls(["realised_q50", "alt_q50"])
    lo, hi = float(min(d["realised_q50"].min(), d["alt_q50"].min())), float(max(d["realised_q50"].max(), d["alt_q50"].max()))
    ax.hexbin(d["realised_q50"], d["alt_q50"], gridsize=35, mincnt=1, extent=(lo, hi, lo, hi), cmap=density_cmap(), norm=LogNorm(vmin=1), linewidths=0.1)
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color=THEME["ref_line"])
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    r = float(np.corrcoef(d["realised_q50"], d["alt_q50"])[0, 1])
    ax.text(0.04, 0.95, f"$r$ = {r:.3f}, $n$ = {d.height}\nmedian |diff| = {float((d['realised_q50'] - d['alt_q50']).abs().median()):.2f} \u00b0C",
            transform=ax.transAxes, va="top", fontsize=S(6), color=THEME["fg"])
    ax.set_xlabel(f"Median under {cfg['headline']} (\u00b0C)")
    ax.set_ylabel(f"Median under {cfg['alternative']} (\u00b0C)")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"best vs alt medians: r = {r:.3f}")


if __name__ == "__main__":
    main()
