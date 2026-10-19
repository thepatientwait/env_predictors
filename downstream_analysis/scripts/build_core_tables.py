import math
import os

import polars as pl

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(script_name)

METRICS_CSV = str(snakemake.input.metrics)
LOGO_METRICS_CSV = str(snakemake.input.logo_metrics)
TOP_MODELS_CSV = str(snakemake.input.top_models)
BEST_WEIGHT_CSV = str(snakemake.input.best_weight)
METADATA_CSV = str(snakemake.input.metadata)

OGT_PATH = str(snakemake.params.ogt_path)
REQUIRE_OGT = bool(snakemake.params.require_ogt)

CORE_SUMMARY_CSV = str(snakemake.output.core_summary)
TARGET_SUMMARY_CSV = str(snakemake.output.target_summary)
OGT_TEMP_SUMMARY_CSV = str(snakemake.output.ogt_temp_summary)
OGT_TEMP_PAIRS_CSV = str(snakemake.output.ogt_temp_pairs)

TEMP_CANDIDATE_COLUMNS = ["temp", "label~temp", "sra_temp", "geo_temp"]


def _to_feature_parts(feature_col: str) -> tuple[str, str]:
    if "/" in feature_col:
        feature_type, sub_type = feature_col.split("/", 1)
        return feature_type, sub_type
    return feature_col, ""


def build_core_summary(top_models: pl.DataFrame, best_weight: pl.DataFrame) -> pl.DataFrame:
    logger.info("Building core summary table...")

    rank_df = (
        best_weight
        .sort(["target", "combined_r2"], descending=[False, True])
        .with_columns(
            pl.col("combined_r2").rank(method="dense", descending=True).over("target").alias("rank_within_target")
        )
        .select(["feature_type", "target", "model", "aggregate", "weight", "rank_within_target"])
    )

    summary = (
        top_models
        .join(
            rank_df,
            on=["feature_type", "target", "model", "aggregate", "weight"],
            how="left",
        )
        .with_columns((pl.col("test_r2") - pl.col("logo_r2")).alias("test_logo_delta"))
        .with_columns(pl.lit("phase1_core").alias("report_scope"))
        .sort("combined_r2", descending=True)
    )

    return summary


def build_target_summary(core_summary: pl.DataFrame) -> pl.DataFrame:
    logger.info("Building target summary table...")

    return (
        core_summary
        .group_by("target")
        .agg([
            pl.len().alias("n_models"),
            pl.max("combined_r2").alias("best_combined_r2"),
            pl.mean("combined_r2").alias("mean_combined_r2"),
            pl.mean("test_logo_delta").alias("mean_test_logo_delta"),
        ])
        .sort("target")
    )


def build_ogt_tables(metadata: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    logger.info("Building OGT vs sample temperature tables...")

    temp_col = next((col for col in TEMP_CANDIDATE_COLUMNS if col in metadata.columns), None)
    if temp_col is None:
        raise ValueError(
            "Metadata is missing a usable temperature column. "
            f"Expected one of: {TEMP_CANDIDATE_COLUMNS}"
        )

    if not os.path.exists(OGT_PATH):
        message = f"OGT predictions file not found: {OGT_PATH}"
        if REQUIRE_OGT:
            raise FileNotFoundError(message)

        logger.warning("%s. Writing empty OGT outputs.", message)
        empty_summary = pl.DataFrame(
            {
                "n_pairs": [],
                "pearson_r": [],
                "mae": [],
                "rmse": [],
                "mean_ogt": [],
                "mean_temp": [],
            },
            schema={
                "n_pairs": pl.Int64,
                "pearson_r": pl.Float64,
                "mae": pl.Float64,
                "rmse": pl.Float64,
                "mean_ogt": pl.Float64,
                "mean_temp": pl.Float64,
            },
        )
        empty_pairs = pl.DataFrame(
            {
                "acc": [],
                "ogt": [],
                "temp": [],
            },
            schema={
                "acc": pl.Utf8,
                "ogt": pl.Float64,
                "temp": pl.Float64,
            },
        )
        return empty_summary, empty_pairs

    ogt = pl.read_csv(OGT_PATH)

    if not {"acc", "ogt"}.issubset(set(ogt.columns)):
        raise ValueError("OGT file must contain columns: acc, ogt")

    pairs = (
        ogt
        .select([
            pl.col("acc").cast(pl.Utf8),
            pl.col("ogt").cast(pl.Float64),
        ])
        .join(
            metadata.select([
                pl.col("acc").cast(pl.Utf8),
                pl.col(temp_col).cast(pl.Float64).alias("temp"),
            ]),
            on="acc",
            how="inner",
        )
        .drop_nulls(["ogt", "temp"])
    )

    if pairs.height == 0:
        summary = pl.DataFrame(
            {
                "n_pairs": [0],
                "pearson_r": [None],
                "mae": [None],
                "rmse": [None],
                "mean_ogt": [None],
                "mean_temp": [None],
            }
        )
        return summary, pairs

    # Polars corr can return None if variance is zero.
    pearson_r = pairs.select(pl.corr("ogt", "temp")).item()

    error_df = pairs.with_columns((pl.col("ogt") - pl.col("temp")).alias("err"))
    mae = error_df.select(pl.mean(pl.col("err").abs())).item()
    rmse = math.sqrt(error_df.select(pl.mean(pl.col("err") ** 2)).item())

    summary = pl.DataFrame(
        {
            "n_pairs": [pairs.height],
            "pearson_r": [pearson_r],
            "mae": [mae],
            "rmse": [rmse],
            "mean_ogt": [pairs.select(pl.mean("ogt")).item()],
            "mean_temp": [pairs.select(pl.mean("temp")).item()],
        }
    )

    return summary, pairs


def main():
    logger.info("Loading upstream tables...")

    metrics = pl.read_csv(METRICS_CSV)
    logo_metrics = pl.read_csv(LOGO_METRICS_CSV)
    top_models = pl.read_csv(TOP_MODELS_CSV)
    best_weight = pl.read_csv(BEST_WEIGHT_CSV)
    metadata = pl.read_csv(METADATA_CSV)

    logger.info(
        "Loaded metrics=%d logo_metrics=%d top_models=%d best_weight=%d metadata=%d",
        metrics.height,
        logo_metrics.height,
        top_models.height,
        best_weight.height,
        metadata.height,
    )

    core_summary = build_core_summary(top_models, best_weight)
    target_summary = build_target_summary(core_summary)
    ogt_summary, ogt_pairs = build_ogt_tables(metadata)

    for out_path in [CORE_SUMMARY_CSV, TARGET_SUMMARY_CSV, OGT_TEMP_SUMMARY_CSV, OGT_TEMP_PAIRS_CSV]:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    core_summary.write_csv(CORE_SUMMARY_CSV)
    target_summary.write_csv(TARGET_SUMMARY_CSV)
    ogt_summary.write_csv(OGT_TEMP_SUMMARY_CSV)
    ogt_pairs.write_csv(OGT_TEMP_PAIRS_CSV)

    logger.info("Core downstream tables written")


if __name__ == "__main__":
    main()
