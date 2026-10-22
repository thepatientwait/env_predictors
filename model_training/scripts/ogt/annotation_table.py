"""Wide per-genome KEGG / eggNOG count table for the genomes that have a temperature label.

The GlobDB annotation files are long (feature, acc, count) and ~10 GB, so they are streamed once, filtered to the
labelled genomes and pivoted. Features present in fewer than `min_prevalence` of those genomes are dropped (they cannot
be learnt, and a 150k-column table is unusable).
"""
import os

import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

KIND = snakemake.wildcards["kind"]
SRC = snakemake.params["sources"][KIND]
FEATURE_COL = SRC["column"]
MIN_PREV = float(snakemake.params["min_prevalence"])

accs = pl.read_csv(snakemake.input["labels"])["acc"].to_list()
long = (pl.scan_csv(SRC["path"], schema_overrides={"count": pl.Float32})
        .filter(pl.col("acc").is_in(accs))
        .select(FEATURE_COL, "acc", "count")
        .collect(engine="streaming"))
n_genomes = long["acc"].n_unique()
logger.info(f"{long.height} rows, {n_genomes} genomes, {long[FEATURE_COL].n_unique()} features before filtering")

keep = (long.group_by(FEATURE_COL).agg(pl.col("acc").n_unique().alias("n"))
        .filter(pl.col("n") >= MIN_PREV * n_genomes)[FEATURE_COL])
wide = (long.filter(pl.col(FEATURE_COL).is_in(keep))
        .group_by("acc", FEATURE_COL).agg(pl.col("count").sum())
        .pivot(on=FEATURE_COL, index="acc", values="count")
        .fill_null(0.0).sort("acc"))
logger.info(f"wide table: {wide.height} genomes x {wide.width - 1} features (prevalence >= {MIN_PREV:.1%})")
os.makedirs(os.path.dirname(snakemake.output["table"]), exist_ok=True)
wide.write_csv(snakemake.output["table"])
