# init
# ----
import polars                       as pl
import numpy                        as np

from sklearn.model_selection    import train_test_split

try:
    from snakemake.script       import snakemake
except ModuleNotFoundError:
    snakemake = None

import os

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(logger_name)

# functions
# ---------
def get_all_labels(
    label_files:    list,
    metadata:       pl.DataFrame
    ) ->            pl.DataFrame:
    """Load all labels and rename columns with 'label~' prefix."""
    
    labels_df = metadata.select('acc')
    
    for label_file in label_files:
        logger.info(f"Loading labels from {label_file}")
        
        # Extract label name from file path
        label_name = os.path.splitext(os.path.basename(label_file))[0]
        
        # Read the label file
        label_data = pl.read_csv(label_file)
        
        # Rename the value column to include label~ prefix
        # Assumes the label file has columns: 'acc' and the label value column
        value_columns = [col for col in label_data.columns if col != 'acc']
        
        if len(value_columns) == 1:
            # Single value column - rename it
            label_data = label_data.rename({value_columns[0]: f'label~{label_name}'})
        else:
            # Multiple value columns - rename all with prefix
            rename_dict = {col: f'label~{label_name}_{col}' for col in value_columns}
            label_data = label_data.rename(rename_dict)
        
        # Join to the main labels dataframe
        labels_df = labels_df.join(label_data, on='acc', how='left')
    
    return labels_df


def group_stratified_train_test_split(
    metadata:   pl.DataFrame,
    labels:     pl.DataFrame,
    target:     str,
    groups:     str,
    test_size:  float = 0.2,
    seed:       int = None
    ) ->        pl.DataFrame:
    '''Splits the data into training and testing sets.'''

    df          = (
        labels
        .drop_nulls(subset=[target])
        .join(metadata.select(['acc', groups]), on='acc', how='left', coalesce=True)
        .sample(fraction=1, shuffle=True, seed=seed)
        )

    group_list  = df[groups].unique(maintain_order=True).to_numpy()

    min_val     = df[target].min()
    max_val     = df[target].max()

    bin_ranges  = np.linspace(min_val, max_val, 11)
    bins        = (
        df.with_columns(
            pl.col(target).cut(bin_ranges[:10], left_closed=True).alias('bin')))

    target_test_bin_counts = bins.group_by('bin').agg((pl.count('bin') * test_size).round(0).alias('count'))
    target_test_bin_counts = dict(target_test_bin_counts.iter_rows())

    test_groups = []
    train_groups = []

    for group in group_list:
        group_df = bins.filter(pl.col(groups) == group)

        group_bin_counts = group_df.group_by('bin').agg(pl.count('bin').alias('count'))
        group_bin_counts = dict(group_bin_counts.iter_rows())
    
        test_group = True

        for bin_ in group_bin_counts:
            if group_bin_counts[bin_] > target_test_bin_counts[bin_]:
                test_group = False
                break

        if test_group:
            test_groups.append(group)
            for bin_ in group_bin_counts:
                target_test_bin_counts[bin_] -= group_bin_counts[bin_]
        else:
            train_groups.append(group)

    test_df = (
        df
        .filter(pl.col(groups).is_in(test_groups))
        .select(pl.col('acc'), pl.lit('test').alias(f'{target}_partition')))

    train_df = (
        df
        .filter(pl.col(groups).is_in(train_groups))
        .select(pl.col('acc'), pl.lit('train').alias(f'{target}_partition'))
)
    full_df = pl.concat([test_df, train_df])

    return full_df


# start
# -----
def main():
    """Main function."""

    if snakemake is None:
        raise RuntimeError('split_data.py must be run by Snakemake.')

    # snakefile parameters
    # --------------------
    filtered_samples_path = snakemake.input['filtered_samples']
    ecoregions_path       = snakemake.input['ecoregions']
    meta_path             = snakemake.input['meta']
    label_paths           = snakemake.input['labels']
    output_path           = snakemake.output['output']

    logger.info('Reading in data...')
    # read in data
    bioprojects      = pl.scan_csv(meta_path).select('acc', 'bioproject')
    filtered_samples = pl.scan_csv(filtered_samples_path).join(bioprojects, on='acc', how='left', coalesce=True).collect()
    ecoregions       = pl.read_csv(ecoregions_path)

    logger.info('Loading all labels...')
    labels = get_all_labels(label_paths, filtered_samples)

    logger.info('Performing stratified train test splits...')
    # stratified train test split for all label columns
    partitions = filtered_samples.select('acc')
    
    # Get all label columns (those starting with 'label~')
    label_columns = [col for col in labels.columns if col.startswith('label~')]
    
    for target in label_columns:
        logger.info(f"Creating partition for {target}")
        target_partitions = group_stratified_train_test_split(filtered_samples, labels, target, 'bioproject', test_size=0.2, seed=42)
        partitions = partitions.join(target_partitions, on='acc', how='left', coalesce=True)

    logger.info('Combining metadata...')
    # combine metadata with labels and partitions
    metadata = (
        filtered_samples
        .join(ecoregions, on='acc', how='left', coalesce=True)
        .join(labels, on='acc', how='left', coalesce=True)
        .join(partitions, on='acc', how='left', coalesce=True)
        .unique('acc', keep='none') # remove any duplicated samples, this indicates unresolvable issues in the metadata e.g. multiple labels for the same sample
        )

    logger.info('Writing metadata to file...')
    # write metadata to file
    metadata.write_csv(output_path)

    logger.info('Done!')

if __name__ == '__main__':
    main()
