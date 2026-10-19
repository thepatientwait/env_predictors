# init
# ----
import polars as pl
import os
import subprocess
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
def get_keggs(kofam_file: Path) -> pl.DataFrame:
    """
    Extract KEGG annotations from a kofamscan output file.
    Implements e-value filtering to keep only the best hit per target.
    
    Parameters
    ----------
    kofam_file : Path
        Path to kofamscan output file
        
    Returns
    -------
    pl.DataFrame
        DataFrame with columns ['KEGG', 'count', 'acc']
    """
    try:
        # Replace multiple spaces with tabs and remove comments
        # kofamscan output is space-delimited with inconsistent spacing
        fixed_file = subprocess.check_output(
            f"sed 's/  */\t/g' {kofam_file} | grep -o '^[^#]*'", 
            shell=True
        )
        
        # Extract accession from filename
        acc = Path(kofam_file).stem.split('.')[0]
        
        # Parse the fixed file
        # Columns: [0] = target (gene), [2] = query (KEGG), [4] = e-value
        df = (
            pl.read_csv(
                fixed_file,
                separator='\t',
                has_header=False,
                columns=[0, 2, 4],
                new_columns=['target', 'query', 'e']
            )
            .sort('e')  # Sort by e-value
            .unique('target', keep='first')  # Keep only best hit per target gene
            .drop(['target', 'e'])  # Don't need these anymore
            .with_columns(pl.lit(acc).alias('acc'))
            .rename({'query': 'KEGG'})
            .group_by(['KEGG', 'acc'])
            .len()
            .rename({'len': 'count'})
        )
        
        return df
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to process {kofam_file} with sed/grep: {e}")
        return pl.DataFrame({'KEGG': [], 'count': [], 'acc': []})
    except Exception as e:
        logger.error(f"Failed to parse {kofam_file}: {e}")
        return pl.DataFrame({'KEGG': [], 'count': [], 'acc': []})


# start
# -----
def main():
    """Main function for KEGG collation."""
    logger.info(f"Globbing annotation files from {ANNOTATION_DIR}...")
    annotation_files = list(ANNOTATION_DIR.rglob('**/*'))
    # Filter out directories and hidden files
    annotation_files = [f for f in annotation_files if f.is_file() and not f.name.startswith('.')]
    logger.info(f"Found {len(annotation_files)} kofamscan output files")
    
    # Process all annotation files
    kegg_dfs = []
    for annotation_file in annotation_files:
        df = get_keggs(Path(annotation_file))
        if not df.is_empty():
            kegg_dfs.append(df)
    
    # Concatenate all results
    if kegg_dfs:
        all_keggs = pl.concat(kegg_dfs, how='diagonal')
        logger.info(f"Collated {len(all_keggs)} KEGG annotations from {len(kegg_dfs)} genomes")
        
        # Pivot to wide format for sample-wise aggregation
        # Format: acc as rows, KEGG as columns, count as values
        all_keggs_wide = (
            all_keggs
            .pivot(
                values='count',
                index='acc',
                columns='KEGG',
                aggregate_function='sum')
            .fill_null(0)
        )
        
        logger.info(f"Pivoted to wide format: {all_keggs_wide.shape}")
        
        # Write output
        all_keggs_wide.write_csv(OUTPUT)
        logger.info(f"Saved KEGG collation to {OUTPUT}")
    else:
        logger.warning("No KEGG annotations found, writing empty file")
        pl.DataFrame({'acc': []}).write_csv(OUTPUT)


if __name__ == '__main__':
    main()
