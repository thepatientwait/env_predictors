# init
# ----
import polars                       as pl
import numpy                        as np

from sklearn.ensemble           import RandomForestRegressor
from boruta                     import BorutaPy

import random

from typing                     import List, Tuple
import os

from snakemake.script import snakemake

# aliasing numpy types since boruta uses outdated numpy types
np.int   = np.int32
np.float = np.float64
np.bool  = np.bool_

# logging
# -------
from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
DATA_FILE   = snakemake.input['data']

METADATA    = snakemake.params['metadata']

TARGET      = snakemake.wildcards['target']

THREADS     = snakemake.threads

TRAIN       = snakemake.output['train']
TEST        = snakemake.output['test']

# functions
# ---------
def split_data(
    df:         pl.DataFrame,
    target:     str,
    metadata:   pl.DataFrame
    ) ->        Tuple[pl.DataFrame, pl.DataFrame]:

    split_map   = metadata.select(
        pl.col('acc'), 
        pl.col(f'label~{target}').alias('target'), 
        pl.col(f'label~{target}_partition').alias('partition')
        )

    train_map   = (
        split_map
        .filter(pl.col('partition') == 'train')
        .select(['acc', 'target'])
        )

    test_map    = (
        split_map
        .filter(pl.col('partition') == 'test')
        .select(['acc', 'target'])
        )

    train       = df.join(train_map, on='acc', how='inner', coalesce=True)
    test        = df.join(test_map, on='acc', how='inner', coalesce=True)

    return train, test


def shuffle_data(
    df:     pl.DataFrame
    ) ->    pl.DataFrame:
    '''Shuffles the data.'''

    column_names = df.columns
    random.shuffle(column_names)
    df = df.select(column_names).sample(fraction=1, shuffle=True)

    return df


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


def main():
    logger.info("Starting feature selection...")
    logger.info("Loading the data...")
    # Load the data
    data        = pl.scan_csv(DATA_FILE).with_columns(pl.exclude(['acc', 'sample']).cast(pl.Float32))
    data        = remove_uncommon_features(data)

    # nulls should be propagated till this point for easy removal of uncommon features
    data        = data.fill_null(0.0).fill_nan(0.0)

    logger.info("Split the data...")
    train, test = split_data(data, TARGET, pl.read_csv(METADATA))
    train       = shuffle_data(train)

    X           = train.drop(['target', 'acc']).to_numpy()
    y           = train['target'].to_numpy()
    features    = train.drop(['target', 'acc']).columns

    # Initialize the random forest regressor
    forest      = RandomForestRegressor(n_jobs=THREADS, max_depth=7)

    # Initialize Boruta feature selector
    boruta      = BorutaPy(forest, n_estimators='auto', perc=85)

    # Perform feature selection
    logger.info("Performing feature selection...")
    boruta.fit(X, y)
    selected_features = [f for b, f in zip(boruta.support_, features) if b]

    train.select(selected_features + ['target', 'acc']).write_csv(TRAIN)
    test.select(selected_features + ['target', 'acc']).write_csv(TEST)

    logger.info("Feature selection completed. Selected features saved to output file.")


if __name__ == '__main__':
    main()
