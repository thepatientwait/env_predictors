"""Validation ladder: R2 of each feature set as validation gets stricter (random CV -> grouped test split -> LOGO),
with metadata-only baselines as reference lines."""
import os

import matplotlib.pyplot as plt
import polars as pl

from common.loaders import add_labels
from common.naming import FEATURE_COLORS, TARGET_LABELS, FACTOR_LABELS
from common.plotting import THEME, S, apply_style, fig_height, fig_width, panel_labels, save_figure, tc
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUTS = list(snakemake.output)
STYLE, VIS = snakemake.params["style"], snakemake.params["vis"]
TARGETS = list(snakemake.params["targets"])
FACTORS = [f for f in snakemake.params["factors"]]
MODEL = snakemake.params["model"]      # the ladder shows ONE model type (the reference); other types are compared in model_selection


def main():
    apply_style(STYLE)
    cv = pl.read_csv(snakemake.input["cv"]).filter(pl.col("model") == MODEL).select("feature_type", "sub_type", "target", pl.lit("Random\nCV").alias("rung"), pl.col("r2"))
    test = pl.read_csv(snakemake.input["test"]).filter(pl.col("model") == MODEL).select("feature_type", "sub_type", "target", pl.lit("Grouped\ntest split").alias("rung"), pl.col("r2"))
    logo = pl.read_csv(snakemake.input["logo"], schema_overrides={"comment": pl.Utf8}).filter(pl.col("factor").is_in(FACTORS) & (pl.col("model") == MODEL)).select(
        "feature_type", "sub_type", "target", pl.col("factor").replace(FACTOR_LABELS).map_elements(lambda f: f"LOGO\n{f.lower()}", return_dtype=pl.Utf8).alias("rung"), "r2")
    df = add_labels(pl.concat([cv, test, logo], how="vertical_relaxed").with_columns(pl.lit(MODEL).alias("model"), pl.lit(None, dtype=pl.Utf8).alias("aggregate"), pl.lit(None, dtype=pl.Utf8).alias("weight")))
    rungs = ["Random\nCV", "Grouped\ntest split"] + [f"LOGO\n{FACTOR_LABELS.get(f, f).lower()}" for f in FACTORS]
    base = pl.read_csv(snakemake.input["baselines"])

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(fig_width(VIS), fig_height(VIS, 3.2)), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, target in zip(axes, TARGETS):
        sub = df.filter(pl.col("target") == target)
        for ft in sub["feature_type"].unique(maintain_order=True):
            s = sub.filter(pl.col("feature_type") == ft)
            pts = [(rungs.index(r), v) for r, v in zip(s["rung"], s["r2"]) if r in rungs]
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=S(3.5), lw=S(1), color=tc(FEATURE_COLORS.get(ft, "#888888")),
                    label=s["feature_label"][0])
        g = base.filter((pl.col("target") == target) & (pl.col("baseline") == "geography_rf"))
        for val, x_range, ls in (("test", (1 - 0.3, 1 + 0.3), "-"), ("bioproject_cv", (2 - 0.3, len(rungs) - 1 + 0.3), "--")):
            r = g.filter(pl.col("validation") == val)
            if r.height:
                ax.hlines(r["r2"][0], *x_range, color=THEME["fg"], lw=S(1), ls=ls, zorder=1,
                          label="Geography-only RF" if val == "test" else None)
        ax.axhline(0, color=THEME["muted"], lw=0.5)
        ax.set_xticks(range(len(rungs))); ax.set_xticklabels(rungs, fontsize=S(5.5))
        ax.set_title(TARGET_LABELS.get(target, target))
    axes[0].set_ylabel("$R^2$")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=S(6))
    panel_labels(axes)
    save_figure(fig, OUTPUTS, VIS["dpi"])


if __name__ == "__main__":
    main()
