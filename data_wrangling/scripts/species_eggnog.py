# init
# ----
import polars as pl
import os
from pathlib import Path
from typing import Dict

# logging
# -------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
ANNOTATION_DIR = Path(snakemake.params['annotation_dir'])
OUTPUT = snakemake.output['output']


# functions
# ---------
def get_ogs(eggNOG_file: Path) -> pl.DataFrame:
    """
    Extract eggNOG OG annotations from a single annotation file.
    
    Parameters
    ----------
    eggNOG_file : Path
        Path to eggNOG mapper annotation file
        
    Returns
    -------
    pl.DataFrame
        DataFrame with columns ['eggNOG_OGs', 'count', 'acc']
    """
    acc = Path(eggNOG_file).stem.split('.')[0]

    try:
        return (
            pl.scan_csv(eggNOG_file, separator='\t', comment_prefix='##')
            .select(
                pl.col('eggNOG_OGs')
                .str.split('@')
                .list.get(0))
            .collect()
            .to_series()
            .value_counts(sort=True)
            .with_columns(pl.lit(acc).alias('acc'))
        )
    except Exception as e:
        logger.warning(f"Failed to read {eggNOG_file} with headers, trying without: {e}")
        try:
            return (
                pl.read_csv(
                    eggNOG_file, 
                    separator='\t', 
                    has_header=False, 
                    comment_prefix='##')
                .to_series(0)
                .str.split('@')
                .list.get(0)
                .value_counts(sort=True)
                .rename({'': 'eggNOG_OGs'})
                .with_columns(pl.lit(acc).alias('acc'))
            )
        except Exception as e2:
            logger.error(f"Failed to process {eggNOG_file}: {e2}")
            return pl.DataFrame({'eggNOG_OGs': [], 'count': [], 'acc': []})


# start
# -----
def main():
    """Main function for eggNOG collation."""
    logger.info(f"Globbing annotation files from {ANNOTATION_DIR}...")
    annotation_files = list(ANNOTATION_DIR.rglob('**/*.annotations'))
    logger.info(f"Found {len(annotation_files)} eggNOG annotation files")
    
    # Process all annotation files
    og_dfs = []
    for annotation_file in annotation_files:
        df = get_ogs(Path(annotation_file))
        if not df.is_empty():
            og_dfs.append(df)
    
    # Concatenate all results
    if og_dfs:
        all_ogs = pl.concat(og_dfs, how='diagonal')
        logger.info(f"Collated {len(all_ogs)} OG annotations from {len(og_dfs)} genomes")
        
        # Pivot to wide format for sample-wise aggregation
        # Format: acc as rows, eggNOG_OGs as columns, count as values
        all_ogs_wide = (
            all_ogs
            .pivot(
                values='count',
                index='acc',
                columns='eggNOG_OGs',
                aggregate_function='sum')
            .fill_null(0)
        )
        
        logger.info(f"Pivoted to wide format: {all_ogs_wide.shape}")
        
        # Write output
        all_ogs_wide.write_csv(OUTPUT)
        logger.info(f"Saved eggNOG collation to {OUTPUT}")
    else:
        logger.warning("No OG annotations found, writing empty file")
        pl.DataFrame({'acc': []}).write_csv(OUTPUT)


if __name__ == '__main__':
    main()
