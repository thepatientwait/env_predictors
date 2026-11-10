# Feature selection on the training rows of one feature set and target: prevalence filter + Boruta
# (microbiome_ml.steps.select_features_table). Writes <selected features>, target, acc for train and test.
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

TARGET      = snakemake.wildcards['target']

summary = steps.select_features_table(
    features        = snakemake.input['data'],
    metadata        = snakemake.params['metadata'],
    label_col       = f'label~{TARGET}',
    partition_col   = f'label~{TARGET}_partition',
    out_train       = snakemake.output['train'],
    out_test        = snakemake.output['test'],
    n_jobs          = snakemake.threads,
)
logger.info(f'Feature selection completed: {summary}')
