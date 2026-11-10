"""Convert the per-batch species feature tables (CSV) into a Parquet table, one file per batch, one batch in memory at a time.

Reading the wide v2 genome_spot CSV with polars costs about 1.9 MB of memory per row, so the 306k-row table cannot be filtered in any
job size; the Parquet table is read by column and row group with flat memory (see ``species_tables.scan_species_wise_features``).
"""
import os
import shutil

from log_config import configure_logger  # redirects stdout/stderr to the rule's log file
from species_tables import batch_csv_to_parquet, union_columns

logger = configure_logger(__file__)

files = list(snakemake.params["batch_files"])
missing = [f for f in files if not os.path.exists(f)]
if missing:
    raise FileNotFoundError(f"{len(missing)} batch tables missing although their done-markers exist, e.g. {missing[:2]}")
out_dir = snakemake.output["parquet_dir"]

# nucleotide: a column absent from a batch is a tRNA anticodon / rRNA subunit none of its genomes has = a count of 0 (as in concat_species_batches.py)
fill = 0.0 if snakemake.wildcards["feature_type"] == "nucleotide" else None
columns = union_columns(files)
logger.info(f"{len(files)} batches, {len(columns) - 1} feature columns")

shutil.rmtree(out_dir, ignore_errors=True)
os.makedirs(out_dir)
total = 0
for i, f in enumerate(files, 1):
    name = os.path.splitext(os.path.basename(f))[0] + ".parquet"
    total += batch_csv_to_parquet(f, os.path.join(out_dir, name), columns, fill)
    logger.info(f"[{i}/{len(files)}] {name}: {total} rows so far")
logger.info(f"Done: {total} rows")
