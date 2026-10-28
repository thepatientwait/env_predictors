"""Tables: the niche variants compared, and the strongest enrichments among the species that disagree with their genome."""
import os

import polars as pl

from common.tables import write_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

vs = pl.read_csv(snakemake.input["variant_summary"])
rel = pl.read_csv(snakemake.input["reliability"])
enr = pl.read_csv(snakemake.input["enrichment"], infer_schema_length=10000)

cols = {"variant": "Variant", "n_supported": "Supported species", "r_vs_measured_optimum": "r (measured optimum)", "n_vs_measured_optimum": "n",
        "r_vs_measured_labels": "r (measured-label niche)", "offset_median": "Median offset (C)", "offset_robust_sd": "Offset robust SD (C)"}
t1 = vs.select([pl.col(c).alias(n) for c, n in cols.items() if c in vs.columns])
write_table(t1, snakemake.params["stem_variants"],
            "Realised-niche variants (sample model _ filter). r = Pearson correlation of the species' median sample temperature with the measured optimum "
            "(species with measured optima) and with the median of the samples that have measured temperature labels only. Offset = realised median - measured optimum.",
            "tab:niche_variants", digits=2)

sig = enr.filter((pl.col("q") < 0.05) & (pl.col("odds_ratio") > 1) & (pl.col("n_hit") >= 5)).sort("q").head(25)
t2 = sig.select(pl.col("level").alias("Level"), pl.col("group").alias("Group"), pl.col("direction").alias("Found"), pl.col("n_group").alias("Species in group"),
                pl.col("n_hit").alias("Disagreeing"), pl.col("odds_ratio").alias("Odds ratio"), pl.col("q").alias("FDR q"))
write_table(t2, snakemake.params["stem_enrichment"],
            "Taxa and habitats enriched among species found colder or warmer than their genome-based growth range predicts (Fisher exact test, "
            "Benjamini-Hochberg FDR q < 0.05, groups with >= 5 disagreeing species).", "tab:niche_enrichment", digits=3)
logger.info(f"variants {t1.height}, enrichments {t2.height}")
