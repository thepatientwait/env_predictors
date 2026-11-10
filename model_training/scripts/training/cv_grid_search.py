# K-fold grid search for one model type, out-of-fold predictions, and (when a test table is given) held-out predictions
# and metrics (microbiome_ml.steps.fit_table_model). Also used by ensemble_cv_grid_search (no test table).
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

MODEL       = snakemake.wildcards['model']
TARGET      = snakemake.wildcards.get('target', '')
FEATURE     = f"{snakemake.wildcards.get('feature_type', '')}/{snakemake.wildcards.get('sub_type', '')}"

summary = steps.fit_table_model(
    train                   = snakemake.input['data'],
    test                    = snakemake.input.get('test_data'),
    model                   = MODEL,
    grid                    = snakemake.config[MODEL],      # hyperparameters.yaml, natural names
    out_model               = snakemake.output['pickle'],
    out_params              = snakemake.output['hyperparams'],
    out_predictions         = snakemake.output['predictions'],
    out_test_predictions    = snakemake.output.get('validation_results'),
    out_test_metrics        = snakemake.output.get('validation_metrics'),
    n_jobs                  = snakemake.threads,
    feature_label           = FEATURE,
    target_label            = TARGET,
)
logger.info(f"Best hyperparameters: {summary['best_params']}")
