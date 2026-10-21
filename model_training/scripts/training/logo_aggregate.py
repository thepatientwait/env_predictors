"""Concatenate per-job LOGO/LOGI files into one table, sorted by r2 (metrics) or importance."""
import polars as pl

kind = snakemake.wildcards.aggregate_kind
files = list(snakemake.input.files)
sort_col = "r2" if "metrics" in kind else "importance"

(pl.scan_csv(files, infer_schema_length=None)
   .sort(sort_col, descending=True)
   .sink_csv(str(snakemake.output.aggregated)))
