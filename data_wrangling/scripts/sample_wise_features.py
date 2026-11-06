# init
# ----
import tempfile
import polars as pl
import numpy as np
import os

from enum               import Enum
from typing             import List
from tqdm               import tqdm


# logging
# -------
from log_config import configure_logger
from species_tables import scan_species_wise_features

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
RELABUND                = snakemake.input['relabund']
TAX_ACC_MAP             = snakemake.input['tax_acc_map']
SPECIES_WISE_FEATURES   = snakemake.input['species_wise_features']

AGGREGATION_METHOD      = snakemake.params['aggregation_method']  # Now a list with single item
WEIGHTING_STRATEGY      = snakemake.params['weighting_strategy']  # Now a list with single item
UNCOMMON_FEATURE_CUTOFF = snakemake.params['uncommon_feature_cutoff']
FEATURE_COL             = snakemake.params.get('feature_col', None)  # Optional parameter for annotation features

OUTPUT                  = snakemake.output['output']

# enums
# -----

class AggregationMethod(Enum):
    ARITHMETIC_MEAN = "arithmetic_mean"
    GEOMETRIC_MEAN = "geometric_mean"
    HARMONIC_MEAN = "harmonic_mean"
    MEDIAN = "median"
    PRESENCE_ABSENCE = "presence_absence"
    TOP_K_ABUNDANT = "top_k_abundant"
    MAX_ABUNDANCE = "max_abundance"
    MIN_ABUNDANCE = "min_abundance"

class WeightingStrategy(Enum):
    NONE = "none"
    ABUNDANCE = "abundance"
    SQRT_ABUNDANCE = "sqrt_abundance"

# helper functions
# ----------------

def _get_feature_columns(species_wise_features: pl.LazyFrame) -> List[str]:
    """Get feature column names (excluding 'taxonomy')"""
    return [col for col in species_wise_features.collect_schema().names() 
            if col not in ('acc', 'sample', 'taxonomy')]

def _apply_weighting(
    joined_data: pl.LazyFrame, 
    weighting: WeightingStrategy
) -> pl.LazyFrame:
    """Apply weighting strategy to joined data"""
    
    if weighting == WeightingStrategy.NONE:
        return joined_data.with_columns(pl.lit(1.0).alias('weight'))
    
    elif weighting == WeightingStrategy.ABUNDANCE:
        return joined_data.with_columns(pl.col('relabund').alias('weight'))
    
    elif weighting == WeightingStrategy.SQRT_ABUNDANCE:
        return joined_data.with_columns(pl.col('relabund').sqrt().alias('weight'))
    
    else:
        raise ValueError(f"Unknown weighting strategy: {weighting}")

# aggregation method functions
# ----------------------------

def aggregate_arithmetic_mean(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Arithmetic mean aggregation with weighting"""
    
    weighted_data = _apply_weighting(joined_data, weighting)
    
    agg_exprs = [
        (pl.col(col) * pl.col('weight')).sum() / pl.col('weight').sum()
        for col in feature_cols
    ]
    
    return (
        weighted_data
        .group_by('sample')
        .agg(agg_exprs)
        .rename({'sample': 'acc'})
    )

def aggregate_geometric_mean(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Geometric mean aggregation with weighting"""
    
    pseudocount = kwargs.get('pseudocount', 1e-8)
    weighted_data = _apply_weighting(joined_data, weighting)
    
    agg_exprs = [
        (((pl.col(col) + pseudocount).log() * pl.col('weight')).sum() / 
         pl.col('weight').sum()).exp().alias(col)
        for col in feature_cols
    ]
    
    return (
        weighted_data
        .group_by('sample')
        .agg(agg_exprs)
        .rename({'sample': 'acc'})
    )

def aggregate_harmonic_mean(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Harmonic mean aggregation with weighting"""
    
    pseudocount = kwargs.get('pseudocount', 1e-8)
    weighted_data = _apply_weighting(joined_data, weighting)
    
    agg_exprs = [
        (pl.col('weight').sum() / 
         (pl.col('weight') / (pl.col(col) + pseudocount)).sum()).alias(col)
        for col in feature_cols
    ]
    
    return (
        weighted_data
        .group_by('sample')
        .agg(agg_exprs)
        .rename({'sample': 'acc'})
    )

def aggregate_median(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Median aggregation (weighted median is approximated)"""
    
    if weighting != WeightingStrategy.NONE:
        logger.warning("Weighted median not implemented, falling back to weighted arithmetic mean")
        return aggregate_arithmetic_mean(joined_data, feature_cols, weighting, **kwargs)
    
    # For unweighted median, we don't need the weight column
    agg_exprs = [pl.col(col).median() for col in feature_cols]
    
    return (
        joined_data
        .group_by('sample')
        .agg(agg_exprs)
        .rename({'sample': 'acc'})
    )

def aggregate_presence_absence(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Presence/absence aggregation (weighting not applicable)"""
    
    min_abundance = kwargs.get('min_abundance', 0.001)
    
    return (
        joined_data
        .filter(pl.col('relabund') >= min_abundance)
        .group_by('sample')
        .agg([
            pl.col('taxonomy').count().alias('richness'),
            pl.col('relabund').sum().alias('total_abundance')
        ])
        .rename({'sample': 'acc'})
    )

def aggregate_max_abundance(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Max abundance aggregation (weighting not applicable)"""
    
    agg_exprs = [
        pl.col(col).filter(pl.col('relabund') == pl.col('relabund').max()).first()
        for col in feature_cols
    ]
    
    return (
        joined_data
        .group_by('sample')
        .agg(agg_exprs)
        .rename({'sample': 'acc'})
    )

def aggregate_min_abundance(
    joined_data: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Min abundance aggregation (weighting not applicable)"""
    
    agg_exprs = [
        pl.col(col).filter(pl.col('relabund') == pl.col('relabund').min()).first()
        for col in feature_cols
    ]
    
    return (
        joined_data
        .group_by('sample')
        .agg(agg_exprs)
        .rename({'sample': 'acc'})
    )

def aggregate_top_k_abundant(
    species_wise_features: pl.LazyFrame,
    relabund: pl.LazyFrame,
    feature_cols: List[str],
    weighting: WeightingStrategy,
    **kwargs
) -> pl.LazyFrame:
    """Top-k abundant taxa aggregation"""
    
    k = kwargs.get('k', 10)
    
    # Get top-k most abundant taxa per sample
    top_k_relabund = (
        relabund
        .with_row_index()
        .group_by('sample')
        .agg([pl.col('taxonomy', 'relabund', 'row_nr').top_k_by('relabund', k=k)])
        .explode(['taxonomy', 'relabund', 'row_nr'])
    )
    
    # Use arithmetic mean on the filtered data
    joined_data = top_k_relabund.join(species_wise_features, on='taxonomy', how='inner', coalesce=True)
    return aggregate_arithmetic_mean(joined_data, feature_cols, weighting, **kwargs)

# strategy mapping
# ----------------

AGGREGATION_STRATEGIES = {
    AggregationMethod.ARITHMETIC_MEAN: aggregate_arithmetic_mean,
    AggregationMethod.GEOMETRIC_MEAN: aggregate_geometric_mean,
    AggregationMethod.HARMONIC_MEAN: aggregate_harmonic_mean,
    AggregationMethod.MEDIAN: aggregate_median,
    AggregationMethod.PRESENCE_ABSENCE: aggregate_presence_absence,
    AggregationMethod.MAX_ABUNDANCE: aggregate_max_abundance,
    AggregationMethod.MIN_ABUNDANCE: aggregate_min_abundance,
    AggregationMethod.TOP_K_ABUNDANT: aggregate_top_k_abundant,
}

# main functions
# --------------

def filter_species_wise_features(
    species_wise_features: pl.LazyFrame,
    relabund: pl.LazyFrame,
    tax_acc_map: pl.LazyFrame
) -> pl.LazyFrame:
    """Filters species-wise features based on a list of accessions."""
    
    filtered_species_wise_features = (
        species_wise_features
        .join(tax_acc_map, on='acc', how='inner')
        .join(relabund, on='taxonomy', how='semi')
        .drop('acc')
    )
    
    return filtered_species_wise_features

def get_sample_features(
    species_wise_features: pl.LazyFrame,
    relabund: pl.LazyFrame,
    method: AggregationMethod = AggregationMethod.ARITHMETIC_MEAN,
    weighting: WeightingStrategy = WeightingStrategy.ABUNDANCE,
    **kwargs
) -> pl.LazyFrame:
    """Convert genome-wise features into sample-wise features."""
    
    feature_cols = _get_feature_columns(species_wise_features)
    
    # Get the appropriate aggregation function
    if method not in AGGREGATION_STRATEGIES:
        raise ValueError(f"Unknown aggregation method: {method}")
    
    aggregation_func = AGGREGATION_STRATEGIES[method]
    
    # Handle top_k_abundant specially since it needs the original DataFrames
    if method == AggregationMethod.TOP_K_ABUNDANT:
        return aggregation_func(species_wise_features, relabund, feature_cols, weighting, **kwargs)
    
    # For other methods, join the data first
    joined_data = relabund.join(species_wise_features, on='taxonomy', how='inner', coalesce=True)
    
    return aggregation_func(joined_data, feature_cols, weighting, **kwargs)


# TODO: move to utils
def remove_uncommon_features(
    feature_set: pl.LazyFrame,
    uncommon_feature_cutoff: float = 0.05,
    chunk_size: int = 10000
) -> pl.DataFrame:
    '''
    Removes columns that only appear in a fraction of the samples.
    Uses chunking with Polars parallel processing for better memory efficiency.

    Parameters:
    feature_set (pl.LazyFrame):
        Features to be filtered.
    uncommon_feature_cutoff (float):
        The ratio of samples a feature must be present in to be retained.
        e.g. 0.05 -> a feature must be present in at least 5% of samples.
    chunk_size (int):
        Number of columns to process in each chunk.

    Returns:
    pl.DataFrame:
        Filtered features.
    '''

    # Get column names without loading full data
    all_columns = feature_set.collect_schema().names() 
    row_count   = feature_set.select(pl.len()).collect(engine='streaming').item()

    uncommon_feature_cutoff_count = int(
            row_count
        *   (1 - uncommon_feature_cutoff))

    logger.debug(f"Feature set shape: {row_count} samples, {len(all_columns)} features")
    logger.debug(f"Uncommon feature cutoff: {uncommon_feature_cutoff_count} samples")
    logger.debug(f"Processing {chunk_size} columns per chunk")

    # Process columns in chunks of specified size
    good_columns = []
    total_chunks = (len(all_columns) + chunk_size - 1) // chunk_size  # Ceiling division
    
    for chunk_idx in range(0, len(all_columns), chunk_size):
        chunk_cols = all_columns[chunk_idx:chunk_idx + chunk_size]
        current_chunk_num = (chunk_idx // chunk_size) + 1
        
        null_counts_expr = [
            pl.col(col).null_count().alias(f"{col}_nulls") 
            for col in chunk_cols
        ]
        
        null_counts_df = feature_set.select(null_counts_expr).collect()
        
        for col in chunk_cols:
            null_count = null_counts_df[f"{col}_nulls"].item()
            if null_count <= uncommon_feature_cutoff_count:
                good_columns.append(col)
        
        logger.debug(f"Processed chunk {current_chunk_num}/{total_chunks} ({len(chunk_cols)} columns)")

    if not good_columns:
        logger.warning("No features passed the uncommon feature cutoff. Returning all features.")
        return feature_set.collect()

    logger.debug(f"Retained {len(good_columns)} out of {len(all_columns)} features")
    return feature_set.select(good_columns).collect()



def remove_uncommon_features_long(
    feature_set: pl.LazyFrame,
    uncommon_feature_cutoff: float = 0.05,
    feature_col: str = 'feature'
) -> pl.DataFrame:

    acc_count = feature_set.select(pl.col('acc')).unique().count().collect().item()

    cutoff = int(acc_count * uncommon_feature_cutoff)

    common_features = (
        feature_set
        .group_by(feature_col)
        .agg(pl.col('acc').count().alias('count'))
        .filter(pl.col('count') >= cutoff)
        .select(feature_col)
        .collect()
        .to_series()
        .to_list()
    )

    return (
        feature_set
        .pivot(
            on=feature_col,
            on_columns=common_features,
            index='acc',
            values='count')
        .with_columns(pl.exclude(['acc', 'count']).cast(pl.Int32))
        .fill_null(0)
        .fill_nan(0)
            )



# start
# -----
def main():
    logger.info("Reading in data...")
    # read in data
    relabund = pl.scan_csv(RELABUND)
    tax_acc_map = pl.scan_csv(TAX_ACC_MAP)
    species_wise_features = scan_species_wise_features(SPECIES_WISE_FEATURES, FEATURE_COL)

    # Get the single method and weighting strategy for this run
    method = AggregationMethod(AGGREGATION_METHOD[0])
    weighting = WeightingStrategy(WEIGHTING_STRATEGY[0])

    with tempfile.NamedTemporaryFile(prefix='sample_wise_features_', suffix='.ipc') as temp_file:
        logger.info("Filtering species-wise features...")

        if FEATURE_COL:
            logger.info(f"Removing uncommon species-wise features based on column '{FEATURE_COL}'...")
            species_wise_features = remove_uncommon_features_long(
                species_wise_features, 
                uncommon_feature_cutoff=UNCOMMON_FEATURE_CUTOFF, 
                feature_col=FEATURE_COL
            )

            logger.info("Sinking intermediate species-wise features...")

            species_wise_features.sink_ipc(temp_file.name)
            species_wise_features = pl.scan_ipc(temp_file.name)

        filtered_species_wise_features = filter_species_wise_features(
            species_wise_features, relabund, tax_acc_map
        )

        logger.info("Sinking filtered species-wise features...")

        filtered_species_wise_features.sink_ipc(temp_file.name)
        filtered_species_wise_features = pl.scan_ipc(temp_file.name)

        # logger.info("Removing uncommon species-wise features...")
        # filtered_species_wise_features = remove_uncommon_features(
        #     filtered_species_wise_features, UNCOMMON_FEATURE_CUTOFF
        # )

        logger.info(f"Generating sample-wise features with {method.value} and {weighting.value}...")
        sample_wise_features = get_sample_features(
            filtered_species_wise_features, 
            relabund,
            method=method,
            weighting=weighting
        )

        # sample_wise_features.sink_csv(temp_file.name)
        # sample_wise_features = pl.scan_csv(temp_file.name)

        # logger.info("Removing uncommon sample-wise features...")
        # sample_wise_features = remove_uncommon_features(
        #     sample_wise_features, UNCOMMON_FEATURE_CUTOFF
        # )

        logger.info("Saving results...")
        sample_wise_features.sink_csv(OUTPUT)

    logger.info("Done!")

if __name__ == '__main__':
    main()