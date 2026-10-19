# init
# ----
import polars as pl

import os

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
ATTR                    = snakemake.input['attr']
META                    = snakemake.input['meta']
COVERAGE                = snakemake.input['coverage']
RELABUND                = snakemake.input['relabund']

STUDY_TITLES            = snakemake.input['study_titles']

BIOME                   = snakemake.input['biome']
LATLON                  = snakemake.input['latlon']
DATES                   = snakemake.input['dates']

OUTPUT                  = snakemake.output['filtered_samples']

# constants
# ---------
MBP_CUTOFF              = snakemake.params['mbp_cutoff']
COV_CUTOFF              = snakemake.params['cov_cutoff']
DOMINATED_SAMPLE_CUTOFF = snakemake.params['dominated_cutoff']


# functions
# ---------
def read_quality_filter() -> pl.DataFrame:
    """Reads in the quality filter and returns a list of samples that pass."""

    # unfiltered metadta
    attr = pl.read_ipc(ATTR)
    meta = pl.read_ipc(META)

    samples_over_1_gbase = (
        meta
        .filter(pl.col('mbases').cast(pl.UInt32) > MBP_CUTOFF)
        .select('acc')
        )

    samples_over_50_coverage = (
        pl
        .read_csv(COVERAGE, separator='\t')
        .rename({'sample': 'acc'})
        .filter(pl.col('taxonomy') == 'Root')
        .drop('taxonomy')
        .filter(pl.col('filled_coverage') > COV_CUTOFF)
        .select('acc')
        )

    filtered_samples = (
        samples_over_50_coverage
        .join(samples_over_1_gbase, on='acc', how='semi')
        )

    return filtered_samples


def dominated_sample_filter(
    filtered_samples:   pl.DataFrame
    ) ->                pl.DataFrame:
    """Filters out the samples that are dominated by a single order"""

    filled_relabund = (
        pl.read_ipc(RELABUND)
        .rename({'sample': 'acc'})
        .join(filtered_samples, on='acc', how='semi')
        )

    order = (
        filled_relabund
        .filter(
                pl.col('tax').str.contains(';o__') 
            &  ~pl.col('tax').str.contains(';f__'))
        )

    not_dominated = (
        order
        .sort('proportion', descending=True)
        .unique('acc', keep='first')
        .filter(pl.col('proportion') < DOMINATED_SAMPLE_CUTOFF)
        .select('acc')
        )

    return not_dominated


def biome_filter(
    filtered_samples:   pl.DataFrame
    ) ->                pl.DataFrame:
    """Filters out the samples that are not from the biomes I manually curated."""

    # cleaned metadata
    biome = pl.read_csv(BIOME, separator='\t')

    good_biomes = [
        'human metagenome',
        'human gut metagenome',
        'wastewater metagenome'
        ]

    good_samples = (
        biome
        .filter(pl.col('organism').is_in(good_biomes))
        )

    filtered_samples = (
        filtered_samples
        .join(good_samples, on='acc', how='semi')
        )

    return filtered_samples


def study_title_filter(
    filtered_samples:   pl.DataFrame
    ) ->                pl.DataFrame:
    """Filters out the study titles that are not relevant to the ecological domain."""

    # study titles
    study_titles = (\
        pl
        .read_csv(
            STUDY_TITLES,
            has_header=False,
            new_columns=['acc' ,'study_title', 'abstract'])
        .filter(pl.col('acc') != 'current output mode: csv')
        )

    SEARCH_TERMS = [
        'viral', 'virome', 'virus', 'viruses',
        'protist', 'protists', 'eukaryote', 'eukaryotes',
        'sort', 'sorted', 'sorting', 'enrich', 'enriched', 'enriching', 
        'exposure', 'exposed', 'incubate', 'incubated', 'incubating', 
        'treat', 'treated', 'treating', 'contaminated', 'contaminating', 
        'cultivated', 'cultivating', 'grown'
    ]

    QUERY = r'(?i)\b' + r'\b|\b'.join(SEARCH_TERMS) + r'\b'

    good_studies = (
        study_titles
        .fill_null('not provided')
        .join(filtered_samples, on='acc', how='semi')
        .filter(
            ~pl.col('study_title').str.contains(QUERY)
        &   ~pl.col('abstract').str.contains(QUERY)
            )
    )

    filtered_samples = (
        filtered_samples
        .join(good_studies, on='acc', how='semi')
        )
        
    return filtered_samples


def parse_cleaned_metadata(
    filtered_samples:   pl.DataFrame
    ) ->                pl.DataFrame:
    "Annotates the filtered samples with metadata."

    # cleaned metadata
    dates  = pl.read_csv(DATES)
    latlon = pl.read_csv(LATLON)
    biome  = pl.read_csv(BIOME, separator='\t')

    fully_wrangled_metadata = (
        filtered_samples
        .join(latlon, on='acc', how='left')
        .join(dates,  on='acc', how='left')
        .join(biome,  on='acc', how='left')
        .drop('prediction', 'host_or_not')
    )

    return fully_wrangled_metadata


# start
# -----
def main():
    """Main function."""

    logger.info('Filtering out low coverage and low quality samples...')
    filtered_samples = read_quality_filter()

    logger.info('Filtering out dominated samples...')
    filtered_samples = dominated_sample_filter(filtered_samples)

    logger.info('Filtering out samples from bad biomes...')
    filtered_samples = biome_filter(filtered_samples)

    logger.info('Filtering out irrelevant study titles...')
    filtered_samples = study_title_filter(filtered_samples)

    logger.info('Putting it all together...')
    final_samples    = parse_cleaned_metadata(filtered_samples)
  
    final_samples.write_csv(OUTPUT)

    logger.info('Done!')

# main
# ----
if __name__ == '__main__':
    main()

