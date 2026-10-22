"""Wide KEGG / eggNOG count table for the genomes of well supported species (one genome per species string).

Streams the ~10 GB long annotation file once. Features present in < min_prevalence of these genomes are dropped; if
`subset` points to a file (one feature per line, or a CSV with a `feature` column), only those features are kept
(e.g. the COG/KO list selected in Koldaeva & Szollosi, bioRxiv 2026).
"""
import os

import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])
KIND = snakemake.wildcards["kind"]
SRC = snakemake.params["sources"][KIND]
COL = SRC["column"]
niche = pl.read_csv(snakemake.input["niche"], infer_schema_length=10000).filter(pl.col("supported")).select("taxonomy")
accs = pl.read_csv(snakemake.input["species_map"]).join(niche, on="taxonomy", how="inner")["acc"].to_list()
long = (pl.scan_csv(SRC["path"], schema_overrides={"count": pl.Float32}).filter(pl.col("acc").is_in(accs))
        .select(COL, "acc", "count").collect(engine="streaming"))
n = long["acc"].n_unique()
subset = snakemake.params["subset"].get(KIND)
if subset:
    txt = open(subset).read().split()
    feats = [t.strip(",") for t in txt if t.strip(",") and t != "feature"]
    long = long.filter(pl.col(COL).is_in(feats))
    logger.info(f"restricted to {len(feats)} listed features")
keep = (long.group_by(COL).agg(pl.col("acc").n_unique().alias("n_g")).filter(pl.col("n_g") >= float(snakemake.params["min_prevalence"]) * n)[COL])
wide = (long.filter(pl.col(COL).is_in(keep)).group_by("acc", COL).agg(pl.col("count").sum())
        .pivot(on=COL, index="acc", values="count").fill_null(0.0).sort("acc"))
logger.info(f"{wide.height} genomes x {wide.width - 1} features")
os.makedirs(os.path.dirname(snakemake.output["table"]), exist_ok=True)
wide.write_csv(snakemake.output["table"])
