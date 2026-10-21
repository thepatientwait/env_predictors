"""Table: mean label by sampling year."""
import polars as pl

from common.loaders import load_top_predictions
from common.naming import TARGET_LABELS
from common.pred_stats import with_source, yearly_means
from common.tables import write_table

VIS = snakemake.params["vis"]
df = with_source(load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                                      snakemake.input["metadata"]))
yearly = yearly_means(df, int(VIS["min_year"]), int(VIS["min_samples_per_year"]))
table = yearly.with_columns(pl.col("target").replace(TARGET_LABELS).alias("Target")).select(
    "Target", pl.col("source").alias("Source"), pl.col("year").alias("Year"), "n",
    pl.col("mean").alias("Mean"), pl.col("sd").alias("SD"), pl.col("sem").alias("SEM"))
write_table(table, snakemake.params["stem"],
            f"Mean label by sampling year (from {VIS['min_year']}, at least {VIS['min_samples_per_year']} samples).",
            "tab:temporal_trend", digits=2)
