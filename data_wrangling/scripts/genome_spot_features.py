# init
# ----
import polars   as pl
import pandas   as pd
import numpy    as np

import os
import sys

from snakemake.script   import snakemake

# from utils import CacheManager, glob_genomes, named_temp_directory
from utils import glob_genomes

# logging
# -------
from log_config import configure_logger
logger = configure_logger(__file__)

# genome spot code
# ----------------
# Source: https://github.com/cultivarium/GenomeSPOT

# Add the path to the genome_spot package to sys.path
parent_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(1, parent_dir)

from genome_spot.bioinformatics.genome import Genome

# snakefile parameters
# --------------------
GLOBDB_GENOME_FNA       = snakemake.input['full_fna']
GLOBDB_PROTEIN_FAA      = snakemake.input['coding_faa']

SPECIES_OUTPUT          = snakemake.output['species_output']

# functions
# ---------

def get_acc(fna_file: str) -> str:
    """Extract accession number from FNA file."""
    return os.path.basename(fna_file).split('.')[0]

def process_genome(
    acc:            str,
    fna:            str,
    faa:            str,
    ) ->            pl.DataFrame:
    """Process a single genome and extract GenomeSPOT features."""

    result = (
        pl.from_pandas(
            pd.DataFrame(
                Genome(
                    contig_filepath=fna,
                    protein_filepath=faa,
                    subsample=1.)
                .measure_genome_features()),
            include_index=True)
        .with_columns(pl.lit(acc).alias('acc')))

    result = (
        result
        .unpivot(
            index='None', 
            on=[col for col in result.columns if col != 'acc' and col != 'None'],
            variable_name='compartment')
        .rename({'None': 'variable'})
        .select(
            (pl.col('variable') + '~' + pl.col('compartment')).alias('feature'),
            pl.col('value'))
        .drop_nulls()
        .transpose(column_names='feature')
        .with_columns(pl.lit(acc).alias('acc'))
    )

    return result

def main():
    logger.info("Processing genome...")
    
    acc = get_acc(GLOBDB_GENOME_FNA)
    
    logger.info(f"Processing genome: {acc}")

    genome_features = process_genome(acc, GLOBDB_GENOME_FNA, GLOBDB_PROTEIN_FAA)

    os.makedirs(os.path.dirname(SPECIES_OUTPUT), exist_ok=True)
    genome_features.write_csv(SPECIES_OUTPUT)

    logger.info("Done!")

if __name__ == "__main__":
    main()
