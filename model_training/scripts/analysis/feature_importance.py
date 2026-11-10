# Feature importances of a trained model: full table (csv) and a bar chart of the top ten
# (microbiome_ml.steps.plot_feature_importances).
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

wc          = snakemake.wildcards

steps.plot_feature_importances(
    model           = snakemake.input['model'],
    train           = snakemake.input['data'],
    out_image       = snakemake.output['image'],
    out_table       = snakemake.output['csv'],
    model_name      = wc['model'],
    target          = wc['target'],
    feature_set     = wc['feature_type'],
    shorten_taxa    = 'relabund' in wc['feature_type'],     # lineage-named features -> last rank
    style           = snakemake.params['mpl_style'],
)
logger.info('Done!')
