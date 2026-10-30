"""Combine test and LOGO performance into one score per model.

combined_r2 = (test_r2 + mean LOGO r2) / 2, with LOGO averaged over the factors that
are not excluded in the config. An optional feature-count penalty multiplies the
combined score by 1 - alpha * ln(n_features / min n_features).

Degenerate predictions (scripts/model_coverage.py): every model gets `degenerate_share`, the share of unlabelled samples with an empty or
shared input row. With scoring.degenerate.penalty the score is multiplied by (1 - degenerate_share); models above
scoring.degenerate.max_share are flagged `excluded_degenerate` (select_models never picks them as best strategy or top model).
"""
import math
import os

import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TEST_METRICS = snakemake.input["test_metrics"]
LOGO_METRICS = snakemake.input["logo_metrics"]
CV_METRICS = snakemake.input["cv_metrics"]
INVENTORY = snakemake.input["inventory"]
COVERAGE = list(snakemake.input["coverage"])
OUTPUT = snakemake.output["scores"]
SCORING = snakemake.params["scoring"]

KEYS = ["feature_type", "sub_type", "target", "model"]
IDS = ["feature_type", "sub_type", "aggregate", "weight", "target", "model"]


def excluded_factors(target):
    return set(SCORING["logo_exclude_factors"]) | set(
        (SCORING.get("logo_exclude_by_target") or {}).get(target, []))


def main():
    test = pl.read_csv(TEST_METRICS).select(
        IDS + [pl.col("r2").alias("test_r2"),
               pl.col("r2_ci_low").alias("test_r2_ci_low"),
               pl.col("r2_ci_high").alias("test_r2_ci_high")])

    cv = pl.read_csv(CV_METRICS).select(
        KEYS + [pl.col("r2").alias("cv_r2"), pl.col("r2_ci_low").alias("cv_r2_ci_low"),
                pl.col("r2_ci_high").alias("cv_r2_ci_high")])
    test = test.join(cv, on=KEYS, how="left")

    logo = pl.read_csv(LOGO_METRICS, schema_overrides={"comment": pl.Utf8})
    kept = pl.concat([
        logo.filter((pl.col("target") == target) & ~pl.col("factor").is_in(sorted(excluded_factors(target))))
        for target in logo["target"].unique(maintain_order=True)
    ]).drop_nulls("r2")
    logo_mean = kept.group_by(KEYS).agg(
        pl.col("r2").mean().alias("logo_r2"),
        pl.col("factor").n_unique().alias("n_logo_factors"),
        pl.col("factor").sort().str.join(",").alias("logo_factors"),
    )

    inv = pl.read_csv(INVENTORY).select(KEYS + ["n_features"])
    scores = test.join(logo_mean, on=KEYS, how="left").join(inv, on=KEYS, how="left")

    no_logo = scores.filter(pl.col("logo_r2").is_null()).height
    if no_logo:
        logger.warning(f"{no_logo} models have no usable LOGO factor; their combined score is null")

    scores = scores.with_columns(((pl.col("test_r2") + pl.col("logo_r2")) / 2).alias("combined_r2"))

    penalty = SCORING["feature_penalty"]
    if penalty["enabled"]:
        min_n = scores["n_features"].min()
        scores = scores.with_columns(
            (1 - float(penalty["alpha"]) * (pl.col("n_features") / min_n).log()).alias("feature_penalty"))
        logger.info(f"feature penalty on: alpha={penalty['alpha']}, min n_features={min_n}")
    else:
        scores = scores.with_columns(pl.lit(1.0).alias("feature_penalty"))
    deg = SCORING["degenerate"]
    cov = pl.concat([pl.read_csv(f) for f in COVERAGE]).select(
        "feature_type", "sub_type", "target", "degenerate_share", "empty_share", "n_unlabelled")
    scores = scores.join(cov, on=["feature_type", "sub_type", "target"], how="left")
    missing = scores.filter(pl.col("degenerate_share").is_null()).height
    if missing:
        raise ValueError(f"{missing} models have no coverage table (model_coverage)")
    shares = (1 - pl.col("degenerate_share")) if deg["penalty"] else pl.lit(1.0)
    scores = scores.with_columns(
        (pl.col("combined_r2") * pl.col("feature_penalty") * shares).alias("score"),
        (pl.col("degenerate_share") > float(deg["max_share"])).alias("excluded_degenerate"))
    for row in scores.filter(pl.col("excluded_degenerate")).select("feature_type", "sub_type", "target", "degenerate_share").unique().sort(
            "target", "feature_type", "sub_type").iter_rows(named=True):
        logger.info(f"excluded (degenerate share {row['degenerate_share']:.3f} > {deg['max_share']}): "
                    f"{row['feature_type']}/{row['sub_type']} {row['target']}")

    scores = scores.sort(["target", "score"], descending=[False, True], nulls_last=True).with_columns(
        pl.col("score").rank("min", descending=True).over("target").cast(pl.Int64).alias("rank_within_target"))

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    scores.write_csv(OUTPUT)
    logger.info(f"wrote {OUTPUT} ({scores.height} rows)")


if __name__ == "__main__":
    main()
