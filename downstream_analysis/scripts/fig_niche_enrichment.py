"""Which taxa, habitats and genome traits characterise species whose realised niche disagrees with their genome?

A  taxa (phylum, class) enriched among species found colder / warmer than expected (log2 odds ratio, Fisher exact, FDR q < 0.05)
B  habitats (dominant metagenome type, domain, biome) enriched in the same way
C  rank correlation of genome traits with the standardised offset z (all species; species with a measured optimum only)
D  AUC of each trait for separating colder-than-expected and warmer-than-expected species from the rest
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
DIR_COLORS = {"colder": "#0072B2", "warmer": "#D55E00"}
TRAIT_NAMES = {"nt_length~all": "Genome length", "total_proteins~all": "Proteins", "mean_pi~all": "Mean pI", "mean_gravy~all": "Hydrophobicity (GRAVY)",
               "mean_zc~all": "Carbon oxidation state", "mean_thermostable_freq~all": "Thermostable residues", "nt_C~all": "C content", "mean_protein_length~all": "Protein length"}


def enrich_panel(ax, enr, levels, k=7):
    d = enr.filter(pl.col("level").is_in(levels) & (pl.col("q") < 0.05) & (pl.col("odds_ratio") > 1) & (pl.col("n_hit") >= 5))
    if levels == ["phylum", "class"]:           # a class that repeats its phylum adds nothing
        d = d.sort("n_group", descending=True).unique(subset=["direction", "n_hit", "n_group"], keep="first")
    rows = []
    for dname in ("colder", "warmer"):
        rows += d.filter(pl.col("direction") == dname).sort("odds_ratio", descending=True).head(k).to_dicts()
    if not rows:
        ax.text(0.5, 0.5, "No group enriched at q < 0.05", transform=ax.transAxes, ha="center", fontsize=S(6), color=THEME["muted"])
        ax.set_xticks([]); ax.set_yticks([])
        return
    rows = sorted(rows, key=lambda r: (r["direction"] != "warmer", r["odds_ratio"]))
    y = np.arange(len(rows))
    ax.barh(y, [np.log2(min(r["odds_ratio"], 1e4)) for r in rows], color=[tc(DIR_COLORS[r["direction"]]) for r in rows])
    ax.set_yticks(y); ax.set_yticklabels([f"{str(r['group'])[:28]} ({r['n_hit']}/{r['n_group']})" for r in rows], fontsize=S(5))
    ax.set_xlabel("log$_2$ odds ratio")
    ax.plot([], [], color=tc(DIR_COLORS["colder"]), lw=4, label="Found colder")
    ax.plot([], [], color=tc(DIR_COLORS["warmer"]), lw=4, label="Found warmer")
    ax.legend(fontsize=S(5.5), loc="lower right")


def main():
    apply_style(STYLE)
    enr = pl.read_csv(snakemake.input["enrichment"], infer_schema_length=10000)
    tr = pl.read_csv(snakemake.input["traits"], infer_schema_length=10000)
    fig, axes = plt.subplots(2, 2, figsize=(fig_width(VIS), fig_height(VIS, 6.4)), squeeze=False)
    enrich_panel(axes[0, 0], enr, ["phylum", "class"])
    enrich_panel(axes[0, 1], enr, ["dominant_organism", "dominant_domain", "dominant_biome"])

    traits = [t for t in TRAIT_NAMES if t in tr["trait"].to_list()]
    y = np.arange(len(traits))[::-1]
    ax = axes[1, 0]
    for subset, marker, color in (("all species", "o", "#0072B2"), ("measured optimum", "s", "#E69F00")):
        d = tr.filter(pl.col("subset") == subset)
        v = [float(d.filter(pl.col("trait") == t)["rho_z"][0]) if d.filter(pl.col("trait") == t).height else np.nan for t in traits]
        ax.scatter(v, y, marker=marker, s=S(14), color=tc(color), label=subset, zorder=3)
    ax.axvline(0, color=THEME["muted"], lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([TRAIT_NAMES[t] for t in traits], fontsize=S(6))
    ax.set_xlabel("Spearman $\\rho$ with the offset z")
    ax.legend(fontsize=S(5.5), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.grid(axis="x", lw=0.3, alpha=0.5)

    ax = axes[1, 1]
    d = tr.filter(pl.col("subset") == "all species")
    for dname, marker in (("colder", "o"), ("warmer", "s")):
        col = f"auc_{dname}"
        if col in d.columns:
            v = [float(d.filter(pl.col("trait") == t)[col][0]) if d.filter(pl.col("trait") == t).height and d.filter(pl.col("trait") == t)[col][0] is not None else np.nan for t in traits]
            ax.scatter(v, y, marker=marker, s=S(14), color=tc(DIR_COLORS[dname]), label=f"Found {dname}", zorder=3)
    ax.axvline(0.5, color=THEME["muted"], lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([TRAIT_NAMES[t] for t in traits], fontsize=S(6))
    ax.set_xlabel("AUC of the trait (0.5 = no separation)")
    ax.legend(fontsize=S(5.5), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])
    logger.info(f"{enr.filter(pl.col('q') < 0.05).height} significant enrichments")


if __name__ == "__main__":
    main()
