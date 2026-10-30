"""Select the best (aggregate, weight) per feature type, the top model per target and the top model per model group.

Models flagged `excluded_degenerate` (too many degenerate predictions, see score_models) are never selected.
Model groups (scoring.model_groups): feature types listed for a group (e.g. taxonomy: [rank_relabund]) form that group; all other feature
types form the group 'genome'. top_models_by_group.csv has the top model of every (target, group), used by the niche analysis to compare
a taxonomy-only with a genome-feature sample model.
"""
import os

import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

SCORES = snakemake.input["scores"]
BEST_STRATEGY = snakemake.output["best_strategy"]
TOP_MODELS = snakemake.output["top_models"]
EXCLUDE = list(snakemake.params["exclude_feature_types"])
GROUPS = {g: list(v) for g, v in snakemake.params["model_groups"].items()}
TOP_BY_GROUP = snakemake.output["top_by_group"]
MODEL_TYPES = snakemake.output["model_types"]

# deterministic ordering: score, then test r2, then names (nulls last)
ORDER = ["score", "test_r2", "feature_type", "sub_type", "model"]
DESCENDING = [True, True, False, False, False]


def pick_first(df, group_cols):
    return (df.sort(group_cols + ORDER, descending=[False] * len(group_cols) + DESCENDING, nulls_last=True)
              .group_by(group_cols, maintain_order=True).first())


def group_of(feature_type):
    for name, types in GROUPS.items():
        if feature_type in types:
            return name
    return "genome"


def model_type_summary(scores):
    """Per target and model type: how it does across the feature sets (the basis for keeping or dropping a model type).

    Per feature set (feature type + sub type) the model types are ranked by score; `wins` counts the feature sets where the type ranks first.
    """
    key = ["feature_type", "sub_type", "target"]
    ranked = scores.with_columns(pl.col("score").rank("min", descending=True).over(key).alias("_rank"),
                                 pl.len().over(key).alias("_n_models"))
    return (ranked.group_by(["target", "model"]).agg(
        pl.len().alias("n_feature_sets"),
        pl.col("score").mean().alias("mean_score"), pl.col("score").median().alias("median_score"), pl.col("score").max().alias("max_score"),
        pl.col("test_r2").mean().alias("mean_test_r2"), pl.col("logo_r2").mean().alias("mean_logo_r2"),
        ((pl.col("_rank") == 1) & (pl.col("_n_models") > 1)).sum().alias("wins"),
        pl.col("excluded_degenerate").sum().alias("n_excluded_degenerate") if "excluded_degenerate" in scores.columns else pl.lit(0).alias("n_excluded_degenerate"))
        .sort(["target", "mean_score"], descending=[False, True]))


def main():
    scores = pl.read_csv(SCORES).drop_nulls("score")
    types = model_type_summary(scores)
    os.makedirs(os.path.dirname(MODEL_TYPES), exist_ok=True)
    types.write_csv(MODEL_TYPES)
    logger.info("model types:\n" + str(types))
    if "excluded_degenerate" in scores.columns:
        dropped = scores.filter(pl.col("excluded_degenerate")).select("feature_type", "sub_type", "target").unique().height
        logger.info(f"{dropped} feature set x target combinations excluded for degenerate predictions")
        scores = scores.filter(~pl.col("excluded_degenerate"))

    best = pick_first(scores, ["feature_type", "target", "model"]).sort(["target", "score"], descending=[False, True])
    eligible = best.filter(~pl.col("feature_type").is_in(EXCLUDE))
    top = pick_first(eligible, ["target"]).sort("target")
    eligible = eligible.with_columns(pl.col("feature_type").map_elements(group_of, return_dtype=pl.Utf8).alias("model_group"))
    by_group = pick_first(eligible, ["target", "model_group"]).sort(["target", "model_group"])

    for path, df in ((BEST_STRATEGY, best), (TOP_MODELS, top), (TOP_BY_GROUP, by_group)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.write_csv(path)
        logger.info(f"wrote {path} ({df.height} rows)")
    for row in top.iter_rows(named=True):
        logger.info(f"top model for {row['target']}: {row['feature_type']}/{row['sub_type']} "
                    f"({row['model']}) score={row['score']:.3f}")
    for row in by_group.iter_rows(named=True):
        logger.info(f"top {row['model_group']} model for {row['target']}: {row['feature_type']}/{row['sub_type']} "
                    f"({row['model']}) score={row['score']:.3f}")


if __name__ == "__main__":
    main()
