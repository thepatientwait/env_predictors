"""Table: the species whose realised temperature niche disagrees most with their genome-based growth range."""
import os

import polars as pl

from common.tables import write_table
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

cfg = snakemake.params["cfg"]
calls = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000).filter(pl.col("disagrees"))
top = calls.sort(pl.col("z_offset").abs(), descending=True).head(int(cfg["top_n"]))
fmt = lambda c, lo, hi: pl.format("{} ({}, {})", pl.col(c).round(1), pl.col(lo).round(1), pl.col(hi).round(1))   # noqa: E731
out = top.select(
    pl.col("species").alias("Species"), pl.col("phylum").alias("Phylum"),
    pl.col("realised_n_samples").alias("Samples"), pl.col("realised_n_bioprojects").alias("Studies"),
    fmt("realised_q50", "h_q50_lo", "h_q50_hi").alias("Realised median (95% CI)"),
    pl.col("realised_q05").alias("Realised 5%"), pl.col("realised_q95").alias("Realised 95%"),
    pl.col("tmin").alias("Tmin"), pl.col("ogt").alias("Topt"), pl.col("tmax").alias("Tmax"),
    pl.col("z_offset").alias("z"), pl.col("z_offset_alt").alias("z (alternative model)"), pl.col("q_offset").alias("FDR q"),
    pl.when(pl.col("ogt_is_measured")).then(pl.lit("measured")).otherwise(pl.lit("predicted")).alias("Optimum"))
write_table(out, snakemake.params["stem"],
            "Species whose realised temperature niche (abundance-weighted sample temperatures, bootstrap 95% CI of the median) departs most from the "
            "genome-based growth range. z = offset of (realised median - Topt) from the offset expected for such a species (calibrated on species with measured "
            "optima), in SD units; q = Benjamini-Hochberg FDR. Species are listed only if the other sample model and the study-balanced mean agree.",
            "tab:niche_disagreements", digits=1)
logger.info(f"{calls.height} disagreements; top {out.height} written")
