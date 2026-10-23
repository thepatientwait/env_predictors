"""Concatenate per-batch species feature tables into one table, streaming batch by batch.

Columns are the union over all batches (a missing column is null for that batch); the full genome_spot
table is ~20 GB as text, so nothing larger than one batch is ever held in memory.
"""
import os

import polars as pl
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(__file__)

files = list(snakemake.params["batch_files"])
missing = [f for f in files if not os.path.exists(f)]
if missing:
    raise FileNotFoundError(f"{len(missing)} batch tables missing although their done-markers exist, e.g. {missing[:2]}")
out = snakemake.output["full_output"]

columns = []
seen = set()
for f in files:
    for c in pl.read_csv(f, n_rows=0).columns:
        if c not in seen:
            seen.add(c)
            columns.append(c)
columns = ["acc"] + [c for c in columns if c != "acc"]

os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "wb") as handle:
    handle.write((",".join(columns) + "\n").encode())
    for f in files:
        df = pl.read_csv(f, infer_schema_length=None)
        # nucleotide: a column absent from a batch is a tRNA anticodon / rRNA subunit none of its genomes has = a count of 0.
        # Other tables (fixed columns) never have missing columns; null would be the honest fill there.
        fill = 0.0 if snakemake.wildcards["feature_type"] == "nucleotide" else None
        df = df.with_columns([pl.lit(fill, dtype=pl.Float64).alias(c) for c in columns if c not in df.columns])
        df.select(columns).write_csv(handle, include_header=False)
