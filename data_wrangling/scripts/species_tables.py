import os

import polars as pl


def scan_species_wise_features(path, feature_col):
    """Lazy scan of the species-wise table.

    A directory is a Parquet table (one file per batch, see ``batch_csv_to_parquet``): it is typed, read by column and row group, and its memory
    does not grow with the number of rows. A wide CSV (nucleotide, genome_spot) is all numbers except ``acc``: say so, because polars types a
    column from the first rows only, and a sparse k-mer column that is 0 there is read as integer and fails at the first ``0.0`` further down
    the 300k-row file (``could not parse 0.0 as dtype i64``, seen on the v2 nucleotide table). Even so, polars needs about 1.9 MB of memory per
    row of the 8,610-column v2 genome_spot CSV (10x its text), about 600 GB for the 306k rows: use the Parquet table for the v2 tables.
    Long annotation tables keep the default."""
    if os.path.isdir(path):
        return pl.scan_parquet(os.path.join(path, "*.parquet"))
    if feature_col:
        return pl.scan_csv(path)
    names = pl.read_csv(path, n_rows=0).columns
    return pl.scan_csv(path, schema_overrides={c: pl.Float64 for c in names if c != "acc"})


def union_columns(csv_files):
    """``acc`` followed by the columns of all batch tables, in order of first appearance."""
    columns, seen = [], {"acc"}
    for f in csv_files:
        for c in pl.read_csv(f, n_rows=0).columns:
            if c not in seen:
                seen.add(c)
                columns.append(c)
    return ["acc"] + columns


def batch_csv_to_parquet(csv_file, out_file, columns, fill, row_group_size=1000):
    """Write one batch table as Parquet with exactly ``columns`` (``acc`` String, the rest Float64).

    A column the batch lacks is ``fill`` (0.0 for nucleotide counts, None otherwise). Written under a temporary name and renamed, so a
    killed job never leaves a half file that the ``*.parquet`` glob would pick up. Returns the number of rows."""
    df = pl.read_csv(csv_file, infer_schema_length=None)
    df = df.with_columns([pl.lit(fill, dtype=pl.Float64).alias(c) for c in columns if c not in df.columns])
    df = df.select(columns).with_columns(pl.exclude("acc").cast(pl.Float64))
    tmp = out_file + ".tmp"
    df.write_parquet(tmp, row_group_size=row_group_size)
    os.replace(tmp, out_file)
    return df.height
