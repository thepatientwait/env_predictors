"""Wide KEGG / eggNOG count table for the genomes of well supported species (one genome per species string).

Streams the ~10 GB long annotation file once. Features present in < min_prevalence of these genomes are dropped; if
`subset` points to a file (one feature per line, or a CSV with a `feature` column), only those features are kept
(e.g. the COG/KO list selected in Koldaeva & Szollosi, bioRxiv 2026).
"""
import os

import numpy as np
import polars as pl
from scipy import sparse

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
keep = (long.group_by(COL).agg(pl.col("acc").n_unique().alias("n_g")).filter(pl.col("n_g") >= float(snakemake.params["min_prevalence"]) * n)[COL]).sort().to_list()
logger.info(f"{len(keep)} features kept")
# memory-light pivot: integer codes -> sparse matrix -> dense row chunks written to CSV
long = long.filter(pl.col(COL).is_in(pl.Series(keep).implode()))
acc_list = sorted(long["acc"].unique().to_list())
rows = long["acc"].replace_strict(acc_list, list(range(len(acc_list))), return_dtype=pl.Int32).to_numpy()
cols = long[COL].replace_strict(keep, list(range(len(keep))), return_dtype=pl.Int32).to_numpy()
vals = long["count"].to_numpy()
del long
X = sparse.coo_matrix((vals, (rows, cols)), shape=(len(acc_list), len(keep)), dtype=np.float32).tocsr()   # duplicates are summed
del rows, cols, vals
os.makedirs(os.path.dirname(snakemake.output["table"]), exist_ok=True)
with open(snakemake.output["table"], "w") as fh:
    fh.write("acc," + ",".join(keep) + "\n")
    for start in range(0, len(acc_list), 2000):
        block = X[start:start + 2000].toarray()
        pl.DataFrame(block, schema=keep).insert_column(0, pl.Series("acc", acc_list[start:start + 2000])).write_csv(fh, include_header=False)
logger.info(f"{len(acc_list)} genomes x {len(keep)} features")
