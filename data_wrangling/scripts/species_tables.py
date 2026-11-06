import polars as pl


def scan_species_wise_features(path, feature_col):
    """Lazy scan of the species-wise table. A wide table (nucleotide, genome_spot) is all numbers except ``acc``: say so, because polars types a
    column from the first rows only, and a sparse k-mer column that is 0 there is read as integer and fails at the first ``0.0`` further down
    the 300k-row file (``could not parse 0.0 as dtype i64``, seen on the v2 nucleotide table). Long annotation tables keep the default."""
    if feature_col:
        return pl.scan_csv(path)
    names = pl.read_csv(path, n_rows=0).columns
    return pl.scan_csv(path, schema_overrides={c: pl.Float64 for c in names if c != "acc"})
