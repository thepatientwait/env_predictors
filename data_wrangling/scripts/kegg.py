# init
# ----
import polars as pl
import numpy as np

from tqdm import tqdm
from typing import List

import os
import tempfile

# logging
# -------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
FILTERED_SAMPLES        = snakemake.input['filtered_samples']
RELABUND                = snakemake.input['relabund']
GLOBDB_TAXONOMY         = snakemake.input['globdb_taxonomy']
KEGG                    = snakemake.input['kegg']
KEGG_MODULES            = snakemake.input['kegg_modules']
KEGG_PATHWAYS           = snakemake.input['kegg_pathways']

OUTPUT_KEGG_MODULES     = snakemake.output['module_output']
OUTPUT_KEGG_PATHWAYS    = snakemake.output['pathway_output']


# functions
# ---------
def get_sample_kegg_features(
    samples: pl.LazyFrame,
    tax_map: pl.LazyFrame, 
    relabund: pl.LazyFrame, 
    keggs: pl.LazyFrame, 
    feature_df: pl.LazyFrame, 
    feature_col_name: str,
    output_file: str,
    n_batches: int = 5
) -> pl.LazyFrame:
    """
    Calculate KEGG module or pathway proportions per sample and pivot to wide format.
    
    Parameters
    ----------
    samples : pl.LazyFrame
        LazyFrame with 'sample' column for filtering
    tax_map : pl.LazyFrame
        Mapping from taxonomy to accession with columns ['taxonomy', 'acc']
    relabund : pl.LazyFrame
        Relative abundance data with columns ['sample', 'taxonomy']
    keggs : pl.LazyFrame
        KEGG annotations with columns ['acc', 'KEGG', 'count']
    feature_df : pl.LazyFrame
        Module or pathway mappings with columns ['KEGG', feature_col_name]
    feature_col_name : str
        Name of the feature column ('module' or 'pathway')
    n_batches : int
        Number of batches to split samples into (default: 5)
    
    Returns
    -------
    pl.LazyFrame
        Wide format LazyFrame with columns ['acc', feature1, feature2, ...]
    """
    
    # Calculate feature counts for normalization
    feature_count_df = feature_df.group_by(feature_col_name).len().sort('len')
    
    # Get list of all features and samples
    all_features = feature_count_df.select(feature_col_name).collect().to_series().to_list()
    sample_list = samples.collect().get_column('sample').to_list()
    n_samples = len(sample_list)
    batch_size = (n_samples + n_batches - 1) // n_batches
    
    logger.info(f'Processing {n_samples} samples in {n_batches} batches for {feature_col_name}')
    logger.info(f'Batch size: ~{batch_size} samples')
    
    pivoted_batches = []
    
    with tempfile.TemporaryDirectory(prefix=f'kegg_{feature_col_name}_') as temp_dir:
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, n_samples)
            batch_samples = sample_list[start_idx:end_idx]
            
            if not batch_samples:
                break
            
            logger.info(f'Batch {batch_idx + 1}/{n_batches}: Processing samples {start_idx} to {end_idx}')
            
            # Create a LazyFrame for this batch of samples
            batch_samples_lf = pl.LazyFrame({'sample': batch_samples})
            
            # Step 1: Filter to samples of interest and species-level taxonomy
            logger.info(f'  Step 1: Filtering relabund...')
            step1_file = os.path.join(temp_dir, f'batch{batch_idx}_step1.ipc')
            filtered_relabund = (
                relabund
                .join(batch_samples_lf, on='sample', how='inner', coalesce=True)
                .filter(pl.col('taxonomy').str.contains(';s__'))
            )
            filtered_relabund.sink_ipc(step1_file)
            filtered_relabund = pl.scan_ipc(step1_file)
            
            # Step 2: Map taxonomy to genome accessions
            logger.info(f'  Step 2: Mapping taxonomy to genome accessions...')
            step2_file = os.path.join(temp_dir, f'batch{batch_idx}_step2.ipc')
            sample_genomes = (
                filtered_relabund
                .join(tax_map, on='taxonomy', how='left', coalesce=True)
                .select(['sample', 'acc'])
            )
            sample_genomes.sink_ipc(step2_file)
            sample_genomes = pl.scan_ipc(step2_file)
            
            # Step 3: Get KEGG annotations for these genomes
            logger.info(f'  Step 3: Getting KEGG annotations...')
            step3_file = os.path.join(temp_dir, f'batch{batch_idx}_step3.ipc')
            sample_keggs = (
                sample_genomes
                .join(keggs, on='acc', how='left', coalesce=True)
                .select(['sample', 'KEGG'])
                .unique()
            )
            sample_keggs.sink_ipc(step3_file)
            sample_keggs = pl.scan_ipc(step3_file)
            
            # Step 4: Map KEGGs to modules/pathways and count per sample
            logger.info(f'  Step 4: Mapping KEGGs to {feature_col_name} and counting...')
            step4_file = os.path.join(temp_dir, f'batch{batch_idx}_step4.ipc')
            sample_feature_counts = (
                sample_keggs
                .join(feature_df, on='KEGG', how='left', coalesce=True)
                .group_by(['sample', feature_col_name])
                .agg(pl.len().alias('count'))
                .drop_nulls()
            )
            sample_feature_counts.sink_ipc(step4_file)
            sample_feature_counts = pl.scan_ipc(step4_file)
            
            # Step 5: Calculate proportion (count / total KEGGs in feature)
            logger.info(f'  Step 5: Calculating proportions...')
            step5_file = os.path.join(temp_dir, f'batch{batch_idx}_step5.ipc')
            sample_feature_proportions = (
                sample_feature_counts
                .join(
                    feature_count_df.rename({'len': 'count_right'}), 
                    on=feature_col_name, 
                    how='left', 
                    coalesce=True
                )
                .select(
                    pl.col('sample'),
                    pl.col(feature_col_name),
                    (pl.col('count') / pl.col('count_right')).alias('proportion')
                )
            )
            sample_feature_proportions.sink_ipc(step5_file)
            sample_feature_proportions = pl.scan_ipc(step5_file)
            
            # Step 6: Pivot this batch to wide format
            logger.info(f'  Step 6: Pivoting batch {batch_idx + 1} to wide format...')
            step6_file = os.path.join(temp_dir, f'batch{batch_idx}_step6.ipc')
            batch_wide = (
                sample_feature_proportions
                .pivot(
                    values='proportion',
                    index='sample',
                    on=feature_col_name,
                    on_columns=all_features,
                )
                .fill_null(0)
                .fill_nan(0)
                .rename({'sample': 'acc'})
            )
            
            # Cast all feature columns to Float64 explicitly
            batch_wide = batch_wide.with_columns([
                pl.col(col).cast(pl.Float64) for col in all_features
            ])
            
            batch_wide.sink_ipc(step6_file)
            pivoted_batches.append(step6_file)
            logger.info(f'  Batch {batch_idx + 1}/{n_batches} complete')
        
        # Step 7: Concatenate all pivoted batches diagonally
        logger.info(f'Step 7: Concatenating {len(pivoted_batches)} pivoted batches...')
        feature_wide = pl.concat(
            [pl.scan_ipc(f) for f in pivoted_batches],
            how='diagonal'
        )

        logger.info(f'Writing final {feature_col_name} features to {output_file}...')
        feature_wide.sink_csv(output_file)
    
    logger.info(f'Completed processing {feature_col_name}')
    return feature_wide





# start
# -----
def main():
    """Main function for KEGG module and pathway aggregation."""

    # load the data
    # -------------
    logger.info("Reading in data...")
    
    # Read samples
    samples = (
        pl.scan_csv(FILTERED_SAMPLES)
        .select(pl.col('acc').alias('sample'))
    )
    
    # Read relabund (species-level only)
    logger.info('Loading relabund...')
    relabund = (
        pl.scan_csv(RELABUND)
        .filter(pl.col('taxonomy').str.contains(';s__'))
    )
    
    # Read GlobDB taxonomy mapping
    logger.info('Loading GlobDB taxonomy mapping...')
    tax_map = (
        pl.scan_csv(
            GLOBDB_TAXONOMY,
            separator='\t',
            has_header=False,
            new_columns=['acc', 'taxonomy'])
        .with_columns(
            pl.col('taxonomy').str.replace_all(' ', '_')
        )
    )
    
    # Read KEGG annotations
    logger.info('Loading KEGG annotations...')
    keggs = pl.scan_csv(KEGG)
    
    # Load KEGG metadata
    logger.info('Loading KEGG metadata...')
    module = (
        pl.scan_csv(
            KEGG_MODULES,
            separator='\t',
            has_header=False,
            new_columns=['module', 'KEGG'])
        .with_columns(
            pl.col('KEGG').str.split(':').list.get(1).alias('KEGG'),
            pl.col('module').str.split(':').list.get(1).alias('module'))
    )

    pathway = (
        pl.scan_csv(
            KEGG_PATHWAYS,
            separator='\t',
            has_header=False,
            new_columns=['pathway', 'KEGG'])
        .with_columns(
            pl.col('KEGG').str.split(':').list.get(1).alias('KEGG'),
            pl.col('pathway').str.split(':').list.get(1).alias('pathway'))
        .filter(pl.col('pathway').str.contains('map'))
    )

    # Process modules
    # ---------------
    logger.info('Processing KEGG modules...')
    kegg_modules_wide = get_sample_kegg_features(
        samples, tax_map, relabund, keggs,
        module, 'module', OUTPUT_KEGG_MODULES
    )

    # Process pathways
    # ----------------
    logger.info('Processing KEGG pathways...')
    kegg_pathways_wide = get_sample_kegg_features(
        samples, tax_map, relabund, keggs,
        pathway, 'pathway', OUTPUT_KEGG_PATHWAYS
    )

    logger.info(f'Saved KEGG features to:\n{OUTPUT_KEGG_MODULES}\n{OUTPUT_KEGG_PATHWAYS}')

if __name__ == '__main__':
    main()