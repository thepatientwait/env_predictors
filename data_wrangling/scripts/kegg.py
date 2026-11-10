# KEGG module and pathway completeness per sample: the share of each module's / pathway's orthologs found in at least one genome of the
# sample (a set, not abundance weighted) (microbiome_ml.steps.kegg_completeness_features).
import os

from log_config import configure_logger
from microbiome_ml import steps

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

steps.kegg_completeness_features(
    profiles        = snakemake.input['relabund'],
    annotations     = snakemake.input['kegg'],
    taxonomy        = snakemake.input['globdb_taxonomy'],
    mappings        = {'module': snakemake.input['kegg_modules'], 'pathway': snakemake.input['kegg_pathways']},
    outputs         = {'module': snakemake.output['module_output'], 'pathway': snakemake.output['pathway_output']},
    samples         = snakemake.input['filtered_samples'],
    keep_if_contains = {'pathway': 'map'},              # reference pathways only
)
logger.info('Done!')
