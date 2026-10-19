# init
# ----
import polars   as pl
import numpy    as np

import os

# logging
# -------
from log_config import configure_logger

logger = configure_logger(__file__)

# snakefile parameters
# --------------------
FILTERED_SAMPLES        = snakemake.input['filtered_samples']
RELABUND                = snakemake.input['relabund']
GLOBDB_LABELS           = snakemake.input['globdb_labels']

GLOBDB_METADATA         = snakemake.input['globdb_metadata']
AA_COUNTS               = snakemake.input['aa_counts']

GENOME_FEATURES         = snakemake.output['output']


def read_metadata(
    globdb_metadata:   str
    ) ->        pl.DataFrame:
    """Get genomic features from GTDB metadata."""

    globdb_meta = (
        pl.read_csv(globdb_metadata, separator='\t')
        .select(
            pl.col('ID')
              .alias('acc'),
            pl.col('genome_size'),
            )
        .unique()
        )

    return globdb_meta


def main():
    logger.info("Reading in data...")
    filtered_samples        = pl.read_csv(FILTERED_SAMPLES)
    relabund                = pl.read_csv(RELABUND)
    aa_count_per_species    = pl.read_csv(AA_COUNTS)
    globdb_labels           = pl.read_csv(GLOBDB_LABELS)
    genome_size             = read_metadata(GLOBDB_METADATA)

    logger.info("Creating sample wise genomic features...")
    all_features = (
        aa_count_per_species
        .with_columns(pl.sum_horizontal(pl.exclude('acc')).alias('total_aa_count'))
        .join(genome_size, on='acc', how='inner')
        .select(
            pl.col('acc'),
            (pl.exclude('total_aa_count', 'acc', 'genome_size', 'protein_count') / pl.col('total_aa_count')),
            (pl.col('genome_size') / (pl.col('total_aa_count') * 3)).alias('coding_density'),
            pl.col('total_aa_count'),
            pl.col('protein_count'))
        )

    feature_column_names = all_features.columns
    feature_column_names.remove('acc')

    genomic_features_per_sample = (
        relabund
        .join(filtered_samples, left_on='sample', right_on='acc', how='semi')
        .join(globdb_labels, on='taxonomy', how='inner')
        .join(all_features, on='acc', how='inner')
        .select(
            (pl.col('sample')),
            (pl.col('relabund')),
            (pl.col(feature_column_names)),
            (pl.col(feature_column_names) * pl.col('relabund')).name.suffix('_weighted'))
        .group_by('sample') 
        .agg(
            (pl.sum("^.*_weighted$")),
            (pl.min(feature_column_names).name.suffix('_min')),
            (pl.max(feature_column_names).name.suffix('_max')),
            (pl.sum('relabund').alias('relabund'))
            ) 
        .select(
            (pl.col('sample').alias('acc')),
            (pl.col("^.*_weighted$") / pl.col('relabund')).name.suffix('_mean'),
            (pl.col("^.*_min$")),
            (pl.col("^.*_max$"))
            )
        )

    logger.info("Writing genomic features to file...")
    genomic_features_per_sample.write_csv(GENOME_FEATURES)

    logger.info("Done!")

if __name__ == '__main__':
    main()
