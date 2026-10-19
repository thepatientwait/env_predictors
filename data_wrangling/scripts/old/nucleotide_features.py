# init
# ----
import polars   as pl
import numpy    as np

import os
import subprocess
import re
import tempfile
import gzip

from joblib     import Parallel, delayed
from tqdm       import tqdm
from itertools  import product
from functools  import partial

from typing     import Tuple, Dict, Optional

from snakemake.script import snakemake

# from utils import CacheManager, handle_gzip, glob_genomes, named_temp_directory
from utils import handle_gzip, glob_genomes, named_temp_directory

# logging
# -------
from log_config import configure_logger

logger = configure_logger(__file__)


# cache manager
# -------------
# cache_manager   = CacheManager(logger=logger, cache_dir='cache')


# init utils
# ----------
# glob_genomes    = cache_manager.cache_results(glob_genomes)
handle_gzip     = partial(handle_gzip, logger=logger, file_arg_name='fna_file')
# snakefile parameters
# --------------------
FILTERED_SAMPLES        = snakemake.input['filtered_samples']
RELABUND                = snakemake.input['relabund']
GLOBDB_LABELS           = snakemake.input['globdb_labels']

FULL_FNA                = snakemake.params['full_fna']
CODING_FNA              = snakemake.params['coding_fna']

THREADS                 = snakemake.threads

WILDCARDS               = snakemake.wildcards

FNA_SPECIES_OUTPUT      = snakemake.output['species_output']
FNA_SAMPLE_OUTPUT       = snakemake.output['sample_output']


# functions
# ---------
def count_kmers(
    seq:    str, 
    k:      int, 
    values: str='GCTA'
    )       -> dict:
    kmers = [''.join(p) for p in product('GCTA', repeat=k)]
    kmer_counts = {kmer: seq.count(kmer) for kmer in kmers}
    total_kmer_count = sum(kmer_counts.values())
    if total_kmer_count > 0:
        kmer_counts = {kmer: count/total_kmer_count for kmer, count in kmer_counts.items()}
    else:
        kmer_counts = {kmer: 0 for kmer in kmers}
    return kmer_counts


def count_codons(
    seq: str
    ) -> dict:
    # Generate all possible 3-character substrings from the sequence
    substrings = [seq[i:i+3] for i in range(0, len(seq), 3)]
    
    # Filter out substrings that are not exactly 3 characters long
    valid_substrings = [s for s in substrings if len(s) == 3]
    
    # Filter out codons that contain non-standard nucleotides
    standard_nts = set('GCTA')
    valid_codons = [codon for codon in valid_substrings if set(codon).issubset(standard_nts)]
    
    # Count unique codons
    codon, codon_count = np.unique(valid_codons, return_counts=True)
    codon_dict = dict(zip(codon, codon_count))
    
    # Calculate codon frequencies
    total_codon_count = sum(codon_dict.values())
    codon_dict = {codon: count/total_codon_count for codon, count in codon_dict.items()}
    
    return codon_dict


def process_seq(
    seq:        str,
    acc:        str,
    prefix:     str,
    regex:      Optional[str] = None,
    item_name:  Optional[str] = None,
    codons:     bool=False
    ) ->        Dict[str, float]:
    """Process a genome."""

    items = []
    if seq.endswith('.gz'):
        open_func = partial(gzip.open, mode='rt')
    else:
        open_func = open

    with open_func(seq) as file:
        seq = ''
        for line in file:
            if line[0] == '>':
                if regex:
                    match = re.search(regex, line)
                    if match:
                        item = match.group(1)
                        items.append(item)
            else:
                seq += line.rstrip()

    nucleotides = list('GCTA')
    dinucleotides = [a+b for a in nucleotides for b in nucleotides]

    # Count nucleotides
    counts = count_kmers(seq, 1)
    counts['acc'] = acc

    # Count dinucleotides
    dinucleotide_counts = count_kmers(seq, 2)
    counts.update(dinucleotide_counts)

    # Add prefix to the start of nucleotides and dinucleotides dict keys
    counts = {prefix + '_' + k if k in nucleotides + dinucleotides else k: v for k, v in counts.items()}

    # Count items
    if item_name:
        item, item_count = np.unique(items, return_counts=True)
        item_dict = dict(zip(item, item_count))
        counts.update({prefix + '_' + item_name + '_' + k: v for k, v in item_dict.items()})
        counts['total_' + prefix + '_' + item_name + '_count'] = sum(item_count)

    # Count codons
    if codons:
        codon_counts = count_codons(seq)
        counts.update({prefix + '_' + k: v for k, v in codon_counts.items()})

    return counts


def define_temp_file(
    genome:     str,
    temp_dir:   str,
    suffix:     str,
    ) ->        Tuple[str, str]:
    """Create a temporary file for a genome."""

    acc         = os.path.basename(genome).split('.')[0]
    temp_file   = os.path.join(temp_dir, acc + suffix)

    if os.path.exists(temp_file):
        os.remove(temp_file)

    return temp_file, acc


# @cache_manager.cache_results
@handle_gzip()
def count_tRNA(
    fna_file:   str,
    temp_dir:   str,
    ) ->        dict:
    """Count amino acids in a genome."""

    temp_file, acc = define_temp_file(fna_file, temp_dir, '.tRNA')

    command = f"tRNAscan-SE -qGQ {fna_file} -a {temp_file}"
    subprocess.run(command, shell=True, stdout=subprocess.DEVNULL)

    tRNA_counts = process_seq(temp_file, acc, 'tRNA', r'\((\w+)\)', 'anticodon')

    os.remove(temp_file)
    
    return tRNA_counts


# @cache_manager.cache_results
@handle_gzip()
def count_rRNA(
    fna_file:   str,
    temp_dir:   str,
    domain_map: pl.DataFrame
    ) ->        dict:
    """Count amino acids in a genome."""

    temp_file, acc = define_temp_file(fna_file, temp_dir, '.rRNA')

    domain_key = (
        domain_map
        .filter(pl.col('acc') == acc)
        .select(
            pl.col('domain')
              .str.replace('Unclassified_', '')
              .str.slice(0, 3)
              .str.to_lowercase()
              .alias('domain'))
        .item()
        )
    
    if domain_key not in ['bac', 'arc']:
        domain_key = 'bac' # GlobDB has 'Unclassified', default to bacteria if not found

    command = f"sed 's/[K,M,R,S,W,Y]/N/g; s/^[ACGT][ACGT][ACGT][ACGT]/GATC/' {fna_file} | barrnap -q -k {domain_key} -o {temp_file}"
    
    subprocess.run(command, shell=True, stdout=subprocess.DEVNULL)

    rRNA_counts = process_seq(temp_file, acc, 'rRNA', r'>\s*(.*?)\s*::', 'subunit')
    
    os.remove(temp_file)
    
    return rRNA_counts


# @cache_manager.cache_results
@handle_gzip()
def count_gDNA(
    fna_file:   str,
    ) ->        dict:
    """Count codons, nucleotides, and dinucleotides in a genome."""

    acc = os.path.basename(fna_file).split('.')[0]
    return process_seq(fna_file, acc, 'gDNA')


# @cache_manager.cache_results
@handle_gzip()
def count_cDNA(
    fna_file:   str,
    ) ->        dict:
    """Count codons, nucleotides, and dinucleotides in a genome."""

    acc = os.path.basename(fna_file).split('.')[0]
    return process_seq(fna_file, acc, 'cDNA', codons=True)


# @cache_manager.cache_results
def process_genomes(
    full_fna:       str,
    coding_fna:     str,
    domain_map:     pl.DataFrame
    ) ->            pl.DataFrame:
    """Generate tRNA/rRNA summary data for all target genomes."""

    full_fna_files      = glob_genomes(full_fna)
    coding_fna_files    = glob_genomes(coding_fna)

    with named_temp_directory(name='nucleotide_features', dir='tmp') as temp_dir:
        logger.info(f"Counting tRNA for {len(full_fna_files)} files...")
        tRNA_results = Parallel(n_jobs=THREADS)(
            delayed(count_tRNA)(fna_file=fna_file, temp_dir=temp_dir) for fna_file in full_fna_files)

        logger.info(f"Counting rRNA for {len(full_fna_files)} files...")
        rRNA_results = Parallel(n_jobs=THREADS)(
            delayed(count_rRNA)(fna_file=fna_file, temp_dir=temp_dir, domain_map=domain_map) for fna_file in full_fna_files)

        logger.info(f"Counting gDNA for {len(full_fna_files)} files...")
        gDNA_results = Parallel(n_jobs=THREADS)(
                delayed(count_gDNA)(fna_file=fna_file) for fna_file in full_fna_files)

        logger.info(f"Counting cDNA for {len(coding_fna_files)} files...")
        cDNA_results = Parallel(n_jobs=THREADS)(
            delayed(count_cDNA)(fna_file=fna_file) for fna_file in coding_fna_files)

    tRNA_df = pl.DataFrame(tRNA_results)
    rRNA_df = pl.DataFrame(rRNA_results)
    gDNA_df = pl.DataFrame(gDNA_results)
    cDNA_df = pl.DataFrame(cDNA_results)

    print(tRNA_df.head())
    print(rRNA_df.head())
    print(gDNA_df.head())
    print(cDNA_df.head())

    full_fna_features = (
        tRNA_df
        .join(rRNA_df, on='acc', how='inner')
        .join(gDNA_df, on='acc', how='inner')
        .join(cDNA_df, on='acc', how='inner')
        )

    return full_fna_features


# def get_sample_features(
#     species_wise_features:  pl.DataFrame,
#     relabund:               pl.DataFrame,
#     labels:                 pl.DataFrame
#     ) ->                    pl.DataFrame:
#     """Covert genome-wise features into sample-wise features."""
#     feature_column_names = species_wise_features.columns
#     feature_column_names.remove('acc')

#     features_per_sample = (
#         relabund
#         .join(labels, on='taxonomy', how='inner', coalesce=True)
#         .join(species_wise_features, on='acc', how='inner', coalesce=True)
#         .select(
#             pl.col('sample').alias('acc'),
#             pl.col(feature_column_names) * pl.col('relabund'),
#             pl.col('relabund'))
#         .group_by('acc')
#         .sum()
#         .select(
#             pl.col('acc'),
#             pl.col(feature_column_names) / pl.col('relabund'))
#         )

#     return features_per_sample


def get_labels(
    globdb_labels: str,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:

        # get ACC to domain mapping for rRNA counting 
    globdb_labels_df        = pl.read_csv(globdb_labels)

    domain_map = (
        globdb_labels_df
        .select(
            pl.col('acc')
              .alias('acc'),
            pl.col('taxonomy')
              .str.split(';')
              .list.get(0)
              .str.replace('d__', '')
              .alias('domain'))
        )
    
    return (
        globdb_labels_df,
        domain_map)

def main():
    logger.info("Generating features from full genomic FNA files...")

    globdb_labels, domain_map   = get_labels(GLOBDB_LABELS)

    full_fna_features           = process_genomes(FULL_FNA, CODING_FNA, domain_map)
    full_fna_features.write_csv(FNA_SPECIES_OUTPUT)


    # logger.info("Generating sample-wise features...")
    # this should be pre-filtered
    # relabund                    = pl.read_csv(RELABUND)
    
    # sample_features             = get_sample_features(full_fna_features, relabund, globdb_labels)
    # sample_features.write_csv(FNA_SAMPLE_OUTPUT)

    logger.info("Done!")


if __name__ == "__main__":
    main()
