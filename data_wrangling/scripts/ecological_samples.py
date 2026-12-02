# init
# ----
import polars   as pl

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
ROOT                    = snakemake.input['root']   
RELABUND                = snakemake.input['relabund']

STUDY_TITLES            = snakemake.input['study_titles']
ORGANISM_ENCODINGS      = snakemake.input['organism_encodings']

BIOME                   = snakemake.input['biome']
LATLON                  = snakemake.input['latlon']
DATES                   = snakemake.input['dates']
DEPTH                   = snakemake.input['depth']

FINAL_SAMPLES           = snakemake.output['filtered_samples']
FILTERED_RELABUND       = snakemake.output['filtered_relabund']
FILTERED_RELABUND_SPP   = snakemake.output['filtered_relabund_spp']


# constants
# ---------
MBP_CUTOFF              = snakemake.params['mbp_cutoff']
COV_CUTOFF              = snakemake.params['cov_cutoff']
DOMINATED_SAMPLE_CUTOFF = snakemake.params['dominated_cutoff']


# functions
# ---------

def read_quality_filter(
    root:       str,
    attr:       str,
    meta:       str
    ) ->        pl.DataFrame:
    """Reads in the quality filter and returns a list of samples that pass."""

    # unfiltered metadata
    root = pl.read_csv(root)
    attr = pl.read_csv(attr)
    meta = pl.read_csv(meta)

    samples_over_1_gbase = (
        meta
        .filter(pl.col('mbases').cast(pl.UInt32) > MBP_CUTOFF)
        .select('acc')
        )

    samples_over_50_coverage = (
        root
        .filter(pl.col('root_coverage') > COV_CUTOFF)
        .select(pl.col('sample').alias('acc'))
        )

    filtered_samples = (
        samples_over_50_coverage
        .join(samples_over_1_gbase, on='acc', how='semi')
        )

    return filtered_samples


def dominated_sample_filter(
    filtered_samples:   pl.DataFrame,
    relabund:           str
    ) ->                pl.DataFrame:
    """Filters out the samples that are dominated by a single order"""
    
    relabund = pl.scan_csv(relabund)

    order = (
        relabund
        .rename({'sample': 'acc'})
        .filter(
                pl.col('taxonomy').str.contains(';o__') 
            &  ~pl.col('taxonomy').str.contains(';f__'))
        .join(filtered_samples.lazy(), on='acc', how='semi')
        )

    not_dominated = (
        order
        .sort('relabund', descending=True)
        .unique('acc', keep='first')
        .filter(pl.col('relabund') < DOMINATED_SAMPLE_CUTOFF)
        .select('acc')
        )

    return not_dominated.collect()


def biome_filter(
    filtered_samples:   pl.DataFrame,
    biome:              str,
    organism_encodings: str
    ) ->                pl.DataFrame:
    """Filters out the samples that are not from the biomes I manually curated."""

    # cleaned metadata
    biome = pl.read_csv(biome)

    good_biomes = (
        pl
        .read_csv(organism_encodings)
        .select('organism')
        )

    good_samples = (
        biome
        .join(good_biomes, on='organism', how='semi')
        )

    filtered_samples = (
        filtered_samples
        .join(good_samples, on='acc', how='semi')
        )

    return filtered_samples


def study_title_filter(
    filtered_samples:   pl.DataFrame,
    study_titles:       str
    ) ->                pl.DataFrame:
    """Filters out the study titles that are not relevant to the ecological domain."""

    # study titles
    study_titles = (
        pl
        .read_csv(
            study_titles,
            new_columns=['acc' ,'study_title', 'abstract'])
        .filter(pl.col('acc') != 'current output mode: csv')
        )

    SEARCH_TERMS = [
        'viral', 'virome', 'virus', 'viruses',
        'protist', 'protists', 'eukaryote', 'eukaryotes',
        'sort', 'sorted', 'sorting', 'enrich', 'enriched', 'enriching', 
        'exposure', 'exposed', 'incubate', 'incubated', 'incubating', 
        'treat', 'treated', 'treating', 'contaminated', 'contaminating', 
        'cultivated', 'cultivating', 'grown',
        'gut', 'guts', 'intestine', 'intestinal', 
        'fecal', 'faecal', 'stool', 'stools',
        'city', 'cities', 'urban', 'town', 'towns', 'tap', 'taps', 
        'waste', 'wastes', 'sewage', 'sewages', 'sewerage', 'sewerages',
        'clinical', 'clinicals', 'patient', 'patients', 'hospital', 'hospitals', 
        'disease', 'diseases', 'infection', 'infections', 'pathogen', 'pathogens', 
        'antibiotic', 'antibiotics', 'drug', 'drugs',
        'human'
    ]

    BAD_TITLES = [
        'North Pond site U1382 metagenome',
        'sediment metagenome Metagenome'
        ]

    QUERY = r'(?i)\b' + r'\b|\b'.join(SEARCH_TERMS) + r'\b'

    good_studies = (
        study_titles
        .fill_null('not provided')
        .join(filtered_samples, on='acc', how='semi')
        .filter(
            ~pl.col('study_title').is_in(BAD_TITLES)
        &   ~pl.col('study_title').str.contains(QUERY)
        &   ~pl.col('abstract').str.contains(QUERY)
            )
        )

    filtered_samples = (
        filtered_samples
        .join(good_studies, on='acc', how='semi')
        )
        
    return filtered_samples


def recover_hot_springs(
    filtered_samples:   pl.DataFrame,
    quality_samples:    pl.DataFrame,
    biome:              str,
    study_titles:       str
    ) ->                pl.DataFrame:
    """
    Add back the hot springs that only failed the dominated sample filter: very hot water is often dominated by one order, so that filter
    removes the hottest samples. They must still pass the read quality and study title filters (without those, single-cell sorts and
    low coverage runs came back in).

    Parameters:
    filtered_samples (pl.DataFrame): 
        The list of samples that have passed all QC steps.
    quality_samples (pl.DataFrame):
        The samples that passed the read quality filter, before the dominated sample filter.

    Returns:
    pl.DataFrame:
        The filtered samples with the dominated hot springs added back in.
    """

    hot_springs = (
        pl
        .read_csv(biome)
        .filter(pl.col('organism') == 'hot springs metagenome')
        .select('acc')
        .join(quality_samples, on='acc', how='semi')
        )
    hot_springs = study_title_filter(hot_springs, study_titles)

    filtered_samples = (
        pl
        .concat([filtered_samples, hot_springs], how='vertical')
        .unique()
        )

    return filtered_samples


def parse_cleaned_metadata(
    filtered_samples:   pl.DataFrame,
    dates:              str,
    latlon:             str,
    depth:              str,
    biome:              str,
    organism_encodings: str,
    ) ->                pl.DataFrame:
    "Annotates the filtered samples with metadata."

    # cleaned metadata
    dates  = pl.read_csv(dates)
    latlon = pl.read_csv(latlon)
    depth  = pl.read_csv(depth)
    biome  = pl.read_csv(biome)
    domain = pl.read_csv(organism_encodings)
    season = (
        dates
        .join(latlon, on='acc', how='left')
        .with_columns(
            pl.when(pl.col('latitude') < 0)
              .then(pl.col('month') * -1)
              .otherwise(pl.col('month')).alias('month'))
        .select(
            pl.col('acc'), 
            pl.when(pl.col('month').is_in([12, 1, 2, -6, -7, -8]))
              .then(pl.lit('winter'))
              .when(pl.col('month').is_in([3, 4, 5, -9, -10, -11]))
              .then(pl.lit('spring'))
              .when(pl.col('month').is_in([6, 7, 8, -12, -1, -2]))
              .then(pl.lit('summer'))
              .otherwise(pl.lit('autumn')).alias('season'))
        )

    fully_wrangled_metadata = (
        filtered_samples
        .join(latlon, on='acc', how='left')
        .join(dates,  on='acc', how='left')
        .join(depth,  on='acc', how='left')
        .join(biome,  on='acc', how='left')
        .join(season, on='acc', how='left')
        .join(domain, on='organism', how='left')
        # .filter(
        #         (pl.col('host_or_not') == 'ecological')
        #     &   (pl.col('prediction')  != 'host'))
        # .drop('prediction', 'host_or_not')
        # .unique()
    )

    return fully_wrangled_metadata


# start
# -----
def main():
    """Main function."""
    logger.info('Parsing community profiles...')
    

    logger.info('Filtering out low coverage and low quality samples...')
    quality_samples = (
        read_quality_filter(
            ROOT, 
            ATTR, 
            META))

    logger.info('Filtering out dominated samples...')
    filtered_samples = (
        dominated_sample_filter(
            quality_samples, 
            RELABUND))

    logger.info('Filtering out samples from bad biomes...')
    filtered_samples = (
        biome_filter(
            filtered_samples, 
            BIOME, 
            ORGANISM_ENCODINGS))

    logger.info('Filtering out irrelevant study titles...')
    filtered_samples = (
        study_title_filter(
            filtered_samples, 
            STUDY_TITLES))

    logger.info('Adding back the hot springs removed by the dominated sample filter...')
    filtered_samples = (
        recover_hot_springs(
            filtered_samples, 
            quality_samples,
            BIOME,
            STUDY_TITLES))

    logger.info('Putting it all together...')
    final_samples = (
        parse_cleaned_metadata(
            filtered_samples,
            DATES,
            LATLON,
            DEPTH,
            BIOME,
            ORGANISM_ENCODINGS))
  
    logger.info(f'Ecological sample metadata written to {FINAL_SAMPLES}.')
    final_samples.write_csv(FINAL_SAMPLES)

    logger.info(f'Filtered relabund written to {FILTERED_RELABUND}.')

    (
        pl
        .scan_csv(RELABUND)
        .join(final_samples.rename({'acc': 'sample'}).lazy(), on='sample', how='semi')
        .sink_csv(FILTERED_RELABUND)
    )

    logger.info(f'Filtered relabund for species written to {FILTERED_RELABUND_SPP}.')

    (
        pl
        .scan_csv(FILTERED_RELABUND)
        .filter(pl.col('taxonomy').str.contains('s__'))
        .sink_csv(FILTERED_RELABUND_SPP)
    )

    logger.info('Done!')

# main
# ----
if __name__ == '__main__':
    main()

