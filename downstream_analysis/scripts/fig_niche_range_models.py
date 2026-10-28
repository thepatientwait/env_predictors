"""Can the realised temperature range (and breadth) of a species be predicted from its genome?

A  cross-validated R2 of the genome models and the two references (taxonomy only; fundamental niche = predicted Tmin/Topt/Tmax only), per target
B  genome-model predictions vs realised median for the best feature set (family-grouped CV)
C  the same for the niche breadth (q95 - q05)
D  gain of each genome feature set over the taxonomic reference (R2 difference), per target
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
TARGET_NAMES = {"q05": "Cold limit (q05)", "q50": "Median (q50)", "q95": "Warm limit (q95)", "breadth": "Breadth (q95 $-$ q05)"}
SHORT_NAMES = {"q05": "Cold limit", "q50": "Median", "q95": "Warm limit", "breadth": "Breadth"}


def main():
    apply_style(STYLE)
    m = pl.read_csv(snakemake.input["metrics"])
    cv = pl.read_csv(snakemake.input["cv_predictions"])
    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.0)), squeeze=False)

    targets = [t for t in TARGET_NAMES if t in m["target"].unique().to_list()]
    genome = m.filter(pl.col("model").str.starts_with("genome:"))
    refs = {"taxonomy_only": ("Taxonomy only", "#999999"), "fundamental_niche_only": ("Fundamental niche only", "#E69F00")}
    ax = axes[0, 0]
    sets = genome["feature_set"].unique().sort().to_list()
    labels = [("Genome: " + s) for s in sets] + [v[0] for v in refs.values()]
    colors = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"][: len(sets)] + [v[1] for v in refs.values()]
    width = 0.8 / len(labels)
    x = np.arange(len(targets))
    for i, (lab, col) in enumerate(zip(labels, colors)):
        vals = []
        for t in targets:
            if lab.startswith("Genome: "):
                r = genome.filter((pl.col("feature_set") == lab[8:]) & (pl.col("target") == t))
            else:
                key = [k for k, v in refs.items() if v[0] == lab][0]
                r = m.filter((pl.col("model") == key) & (pl.col("target") == t)).head(1)
            vals.append(float(r["r2"][0]) if r.height else np.nan)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, color=tc(col), label=lab)
    ax.set_xticks(x); ax.set_xticklabels([SHORT_NAMES[t] for t in targets], fontsize=S(6))
    ax.set_ylabel("Cross-validated $R^2$ (family-grouped)")
    ax.axhline(0, color=THEME["muted"], lw=0.6)
    ax.legend(fontsize=S(5), loc="upper right", ncol=1)

    best_set = genome.filter(pl.col("target") == "q50").sort("r2", descending=True)["feature_set"][0] if genome.height else None
    for ax, t in ((axes[0, 1], "q50"), (axes[1, 0], "breadth")):
        d = cv.filter((pl.col("feature_set") == best_set) & (pl.col("target") == t)) if best_set else cv.head(0)
        if d.height:
            lo = float(min(d["real"].min(), d["pred"].min())); hi = float(max(d["real"].max(), d["pred"].max()))
            hb = ax.hexbin(d["real"], d["pred"], gridsize=35, mincnt=1, extent=(lo, hi, lo, hi), cmap=density_cmap(), norm=LogNorm(vmin=1), linewidths=0.1)
            ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color=THEME["ref_line"])
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
            real, pred = d["real"].to_numpy(), d["pred"].to_numpy()
            r2 = 1 - np.sum((real - pred) ** 2) / np.sum((real - real.mean()) ** 2)
            ax.text(0.04, 0.95, f"$R^2$ = {r2:.2f}, $n$ = {d.height}", transform=ax.transAxes, va="top", fontsize=S(6), color=THEME["fg"])
        ax.set_xlabel(f"Realised {TARGET_NAMES[t]} (\u00b0C)")
        ax.set_ylabel("Predicted from genome (\u00b0C)")
        ax.set_title(f"Feature set: {best_set}", fontsize=S(7))

    ax = axes[1, 1]
    ref = m.filter(pl.col("model") == "taxonomy_only").select("target", pl.col("r2").alias("r2_tax"))
    g = genome.join(ref, on="target").with_columns((pl.col("r2") - pl.col("r2_tax")).alias("gain"))
    for i, s_ in enumerate(sets):
        vals = [float(g.filter((pl.col("feature_set") == s_) & (pl.col("target") == t))["gain"][0]) if g.filter((pl.col("feature_set") == s_) & (pl.col("target") == t)).height else np.nan
                for t in targets]
        ax.bar(x + i * (0.8 / len(sets)) - 0.4 + 0.4 / len(sets), vals, 0.8 / len(sets), color=tc(["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"][i]), label=s_)
    ax.axhline(0, color=THEME["muted"], lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([SHORT_NAMES[t] for t in targets], fontsize=S(6))
    ax.set_ylabel("$R^2$ gain over taxonomy only")
    ax.legend(fontsize=S(5.5), loc="best")
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"best feature set for the median: {best_set}")


if __name__ == "__main__":
    main()
