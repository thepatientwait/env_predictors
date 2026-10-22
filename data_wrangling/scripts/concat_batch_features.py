"""Concatenate per-genome feature files of one batch into a single table."""
import os

import polars as pl
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(__file__)

INT_TYPES = [pl.Int8, pl.Int16, pl.Int32, pl.Int64]

dfs = []
for file in snakemake.input.species_files:
    if os.path.exists(file) and os.path.getsize(file) > 0:
        try:
            df = pl.read_csv(file)
            if not df.is_empty():
                # cast integer columns to Float64 so the files can be stacked
                df = df.with_columns([pl.col(c).cast(pl.Float64) for c in df.columns if df[c].dtype in INT_TYPES])
                dfs.append(df)
        except Exception as e:
            print(f"Error reading {file}: {e}")

out = snakemake.output.batch_output
if dfs:
    pl.concat(dfs, how="diagonal").write_csv(out)
else:
    pl.DataFrame().write_csv(out)   # empty file if no data
