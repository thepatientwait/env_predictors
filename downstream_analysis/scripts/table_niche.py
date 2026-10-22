"""Table: the species whose realised niche disagrees most with their genome-based growth range."""
import polars as pl

from common.tables import write_table
import os
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

cfg = snakemake.params["cfg"]
niche = pl.read_csv(snakemake.input["niche"]).filter(pl.col("disagrees"))
top = niche.with_columns(pl.min_horizontal(pl.col("z_offset").abs(), pl.col("z_offset_alt").abs()).alias("_a")).sort("_a", descending=True).head(int(cfg["top_n"]))
out = top.select(
    pl.col("species").alias("Species"), pl.col("phylum").alias("Phylum"),
    pl.col("realised_n_samples").alias("Samples"), pl.col("realised_n_bioprojects").alias("Studies"),
    pl.col("realised_q50").alias("Realised median"), pl.col("realised_q05").alias("Realised 5%"), pl.col("realised_q95").alias("Realised 95%"),
    pl.col("tmin").alias("Tmin"), pl.col("ogt").alias("Topt"), pl.col("tmax").alias("Tmax"),
    pl.col("z_offset").alias("z (taxonomic)"), pl.col("z_offset_alt").alias("z (genome features)"),
    pl.when(pl.col("ogt_measured").is_not_null()).then(pl.lit("measured")).otherwise(pl.lit("predicted")).alias("Optimum"))
write_table(out, snakemake.params["stem"],
            "Species whose realised temperature niche (abundance-weighted sample temperatures) departs most from the genome-based "
            "growth range. z = offset of (realised median - Topt) from the calibration offset of species with measured optima, in SD units.",
            "tab:niche_disagreements", digits=1)
