# Leave-one-group-out (LOGO) and leave-one-group-in (LOGI) for one tuned model (microbiome_ml.steps.logo_table / logi_table).
#   LOGO: every group of `group_factor` is predicted by a model that never saw it  -> robustness across groups
#   LOGI: inside every group, cross-validation plus a holdout of that group        -> signal strength within groups
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

wc          = snakemake.wildcards
FEATURE     = f"{wc['feature_type']}/{wc['sub_type']}"
common      = dict(
    train           = snakemake.input['data'],
    metadata        = snakemake.params['metadata'],
    model           = wc['model'],
    params          = snakemake.input['best_params'],
    group_factor    = wc['group_factor'],
    feature_label   = FEATURE,
    target_label    = wc['target'],
    n_jobs          = snakemake.threads,
)

logger.info(f"Leave one group out on {wc['group_factor']}...")
logo = steps.logo_table(
    out_predictions = snakemake.output['predictions'],
    out_metrics     = snakemake.output['metrics'],
    out_importances = snakemake.output['importances'],
    **common,
)
if logo is None:
    raise SystemExit(f"Only one group in {wc['group_factor']}; nothing to do")

logger.info(f"Leave one group in (cross-validation inside each {wc['group_factor']} group)...")
steps.logi_table(
    out_predictions         = snakemake.output['logi_predictions'],
    out_metrics             = snakemake.output['logi_metrics'],
    out_importances         = snakemake.output['logi_importances'],
    out_holdout_predictions = snakemake.output['logi_holdout_predictions'],
    out_holdout_metrics     = snakemake.output['logi_holdout_metrics'],
    **common,
)
logger.info('Done!')
