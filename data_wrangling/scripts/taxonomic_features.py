# Relative abundance of the taxa at one rank, per sample (microbiome_ml.steps.rank_features).
import os

from log_config import configure_logger
from microbiome_ml import steps

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

RELABUND        = snakemake.input['relabund']
TAXONOMIC_RANK  = snakemake.wildcards['rank']
OUTPUT          = snakemake.output['output']

logger.info(f'Creating feature set for taxonomic rank: {TAXONOMIC_RANK}...')
steps.rank_features(RELABUND, TAXONOMIC_RANK, OUTPUT, id_column='acc')
logger.info('Done!')
