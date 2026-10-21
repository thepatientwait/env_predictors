# init
# ----
import polars                       as pl
import numpy                        as np

from sklearn.model_selection    import train_test_split

try:
    from snakemake.script       import snakemake
except ImportError:
    # Snakemake injects `snakemake` into the script's globals; the import above is only a convenience
    snakemake = globals().get('snakemake')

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


def add_label_source(df: pl.DataFrame, mapping: dict) -> pl.DataFrame:
    """`label~<t>_source`: 'measured' where a measured label exists, else 'gridded' where a gridded one does."""
    for target in mapping:
        grid = f'labelgrid~{target}'
        if f'label~{target}' not in df.columns or grid not in df.columns:
            continue
        df = df.with_columns(
            pl.when(pl.col(f'label~{target}').is_not_null()).then(pl.lit('measured'))
              .when(pl.col(grid).is_not_null()).then(pl.lit('gridded'))
              .otherwise(None).alias(f'label~{target}_source'))
    return df


def get_gridded_labels(
    gridded_files:  dict,
    mapping:        dict,
    metadata:       pl.DataFrame
    ) ->            pl.DataFrame:
    """Gridded/climatology labels per target, as `labelgrid~<target>` (+ `_product` = ocean|land).

    `gridded_files`  {'ocean': path, 'land': path}
    `mapping`        {target: {'ocean': column, 'land': column}}; an absent product means none exists
                     (e.g. no gridded oxygen on land). Ocean takes precedence where both exist.
    These are modelled / climatological estimates, not measurements, so they live in separate
    columns and never overwrite `label~<target>`.
    """
    tables = {name: pl.read_csv(path, infer_schema_length=10000) for name, path in gridded_files.items()}
    out = metadata.select('acc')
    for target, cols in mapping.items():
        parts = []
        for product in ('ocean', 'land'):
            col = cols.get(product)
            if not col or product not in tables:
                continue
            parts.append(
                tables[product]
                .select('acc', pl.col(col).cast(pl.Float64, strict=False).fill_nan(None).alias('value'))
                .drop_nulls('value')
                .unique('acc', keep='first')
                .with_columns(pl.lit(product).alias('product')))
        if not parts:
            continue
        gridded = pl.concat(parts).unique('acc', keep='first', maintain_order=True)
        out = out.join(
            gridded.select('acc', pl.col('value').alias(f'labelgrid~{target}'),
                           pl.col('product').alias(f'labelgrid~{target}_product')),
            on='acc', how='left', coalesce=True)
    return out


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

    # gridded labels as a separate, clearly-marked third label set
    gridded_files = dict(snakemake.params['gridded_files'])
    missing = [p for p in gridded_files.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'gridded label files missing: {missing}; run `snakemake ocean_annotations land_annotations` first')
    mapping       = snakemake.params.get('gridded_mapping') or {}
    gridded       = None
    if gridded_files and mapping:
        logger.info('Loading gridded labels...')
        gridded = get_gridded_labels(gridded_files, mapping, filtered_samples)
        grid_cols = [c for c in gridded.columns if c.startswith('labelgrid~') and not c.endswith('_product')]
        for col in grid_cols:
            logger.info(f"Creating partition for {col}")
            grid_labels = gridded.select('acc', col)
            part = group_stratified_train_test_split(filtered_samples, grid_labels, col, 'bioproject', test_size=0.2, seed=42)
            partitions = partitions.join(part, on='acc', how='left', coalesce=True)

    logger.info('Combining metadata...')
    # combine metadata with labels and partitions
    metadata = (
        filtered_samples
        .join(ecoregions, on='acc', how='left', coalesce=True)
        .join(labels, on='acc', how='left', coalesce=True)
        .join(partitions, on='acc', how='left', coalesce=True)
        .pipe(lambda df: df if gridded is None else df.join(gridded, on='acc', how='left', coalesce=True))
        .pipe(lambda df: add_label_source(df, mapping))
        .unique('acc', keep='none') # remove any duplicated samples, this indicates unresolvable issues in the metadata e.g. multiple labels for the same sample
        )

    logger.info('Writing metadata to file...')
    # write metadata to file
    metadata.write_csv(output_path)

    logger.info('Done!')

if __name__ == '__main__':
    main()
