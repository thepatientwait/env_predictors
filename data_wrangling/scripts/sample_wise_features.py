# Species-level (genome) features -> sample-level features, weighted by the species' relative abundance in the sample
# (microbiome_ml.steps.aggregate_features / aggregate_annotation_features).
#
#   wide tables (nucleotide, genome_spot): one row per genome, one column per feature; aggregated lazily, FEATURE_COLUMN_CHUNK columns at a time
#   long annotation tables (eggnog, kegg):   one row per (genome, feature, count); aggregated on a sparse matrix, never pivoted
import os

from log_config import configure_logger
from microbiome_ml import steps

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

RELABUND                = snakemake.input['relabund']
TAX_ACC_MAP             = snakemake.input['tax_acc_map']
SPECIES_WISE_FEATURES   = snakemake.input['species_wise_features']

METHOD                  = snakemake.params['aggregation_method'][0]       # a list with a single item
WEIGHTING               = snakemake.params['weighting_strategy'][0]
UNCOMMON_FEATURE_CUTOFF = snakemake.params['uncommon_feature_cutoff']     # long tables: keep features in >= this share of genomes
FEATURE_COL             = snakemake.params.get('feature_col', None)       # set for annotation (long) tables only
OUTPUT                  = snakemake.output['output']

FEATURE_COLUMN_CHUNK    = 1000          # columns aggregated at a time (peak memory grows ~5 MB per column)

# retired combinations: fail loudly instead of writing a table that is not what its name says
if METHOD == 'presence_absence':
    raise ValueError('presence_absence is retired (it only wrote richness and total abundance); use the richness method if you need those')
if METHOD == 'median' and WEIGHTING != 'none':
    raise ValueError('a weighted median is not implemented (it would silently be the weighted mean, a duplicate of arithmetic_mean); use weighting none')

logger.info(f'Aggregating {SPECIES_WISE_FEATURES} with {METHOD} and {WEIGHTING}...')
if FEATURE_COL:
    steps.aggregate_annotation_features(
        profiles        = RELABUND,
        annotations     = SPECIES_WISE_FEATURES,
        feature_col     = FEATURE_COL,
        out             = OUTPUT,
        method          = METHOD,
        weighting       = WEIGHTING,
        taxonomy_map    = TAX_ACC_MAP,
        min_prevalence  = UNCOMMON_FEATURE_CUTOFF,
    )
else:
    steps.aggregate_features(
        profiles            = RELABUND,
        species_features    = SPECIES_WISE_FEATURES,
        out                 = OUTPUT,
        method              = METHOD,
        weighting           = WEIGHTING,
        taxonomy_map        = TAX_ACC_MAP,
        chunk_columns       = FEATURE_COLUMN_CHUNK,
    )
logger.info('Done!')
