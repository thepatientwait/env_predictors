# init
# ----
import polars as pl
import os

from typing import List

from snakemake.script import snakemake

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
RELABUND                    = snakemake.input['relabund']
TAXONOMIC_RANK              = snakemake.wildcards['rank']
OUTPUT                      = snakemake.output['output']

# functions
# ---------
def get_taxonomic_label(taxonomic_rank: str) -> str:
    """Get the taxonomic label prefix for a given rank."""
    rank_map = {
        'phylum': 'p__',
        'class': 'c__', 
        'order': 'o__',
        'family': 'f__',
        'genus': 'g__'
    }
    return rank_map[taxonomic_rank]

def create_rank_feature_set(
    relabund:              pl.DataFrame, 
    taxonomic_rank:        str,
    output_file:          str
    ) ->                  None:
    """Create a feature set for a specific taxonomic level."""
    
    taxonomic_label = get_taxonomic_label(taxonomic_rank)
    
    logger.info(f"Processing taxonomic rank: {taxonomic_rank} (label: {taxonomic_label})")
    
    # Filter for the specific taxonomic level
    rank_features = (
        relabund
        .filter(pl.col('taxonomy').str.contains(f'^.*;{taxonomic_label}[^;]*$'))
    )
    
    logger.info(f"Found {rank_features.height} records for {taxonomic_rank}")
    
    # Get unique taxa for this rank
    unique_taxa = (
        rank_features
        .select('taxonomy')
        .unique()
        .get_column('taxonomy')
        .to_list()
    )
    
    logger.info(f"Found {len(unique_taxa)} unique taxa for {taxonomic_rank}")
    
    # Create the feature matrix
    rank_features_matrix = (
        rank_features
        .rename({'sample': 'acc'})
        .group_by('acc')
        .agg([
            pl.col('relabund')
            .filter(pl.col('taxonomy') == taxon)
            .first()
            .alias(taxon)
            for taxon in unique_taxa
        ])
    )
    
    # Write to output file
    rank_features_matrix.write_csv(output_file)
    
    logger.info(f"Saved {taxonomic_rank} features to {output_file}")

def main():
    logger.info('Loading relabund data...')
    relabund = pl.read_csv(RELABUND)

    logger.info(f'Creating feature set for taxonomic rank: {TAXONOMIC_RANK}...')
    create_rank_feature_set(relabund, TAXONOMIC_RANK, OUTPUT)

    logger.info('Done!')

# main
# ----
if __name__ == '__main__':
    main()

