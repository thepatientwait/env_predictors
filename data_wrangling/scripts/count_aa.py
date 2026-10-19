# init
# ----
import polars   as pl
import numpy    as np

import os

from joblib     import Parallel, delayed
from tqdm       import tqdm
from glob       import glob

from utils import tqdm_joblib


# logging
# -------
from log_config import configure_logger

logger = configure_logger(__file__)


# snakefile parameters
# --------------------
FAA                     = snakemake.params['faa']
OUTPUT_AA_COUNTS        = snakemake.output['aa_counts']


# functions
# ---------
def process_genome(
    genome:     str
    ) ->        dict:
    """Count amino acids in a genome."""

    with open(genome) as file:
        seq = ''
        protein_count = 0
        for line in file:
            if line[0] == '>':
                continue
            seq += line.rstrip()
            protein_count += 1
        character, count = np.unique(np.array(list(seq),dtype=str), return_counts=True)
        count_dict = dict(zip(character, count))

    amino_acids = list('ACDEFGHIKLMNPQRSTVWY')
    counts = {aa: count_dict.get(aa, 0) for aa in amino_acids}
    counts['protein_count'] = protein_count
    counts['acc'] = os.path.basename(genome).split('.')[0]

    return counts


def count_aa(
    faa:   str
    ) ->        pl.DataFrame:
    """Count amino acids in all genomes."""

    faa_files = sorted(glob(faa, recursive=True, include_hidden=True), key=lambda x: x.split('/')[-1])
    faa_files = [f for f in faa_files if os.path.isfile(f)]

    with tqdm_joblib(tqdm(desc="Processing genomes", total=len(faa_files))) as progress_bar:
        results = Parallel(n_jobs=-1)(delayed(process_genome)(genome) for genome in faa_files)

    aa_count_per_species = (
        pl 
        .DataFrame(results) 
        .with_columns(pl.col('acc').str.split('.').list.get(0).alias('acc'))
        )

    return aa_count_per_species


def main():
    logger.info("Counting amino acids...")
    aa_count_per_species = count_aa(FAA)
    aa_count_per_species.write_csv(OUTPUT_AA_COUNTS)

    logger.info("Done!")


if __name__ == '__main__':
    main()
