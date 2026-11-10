# Leave-one-group-out predictions: density plot plus the error histogram coloured by the held-out group
# (microbiome_ml.steps.plot_logo_predictions).
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

wc          = snakemake.wildcards
TARGET_MAP  = {'ph': 'pH', 'oxy': 'Oxygen', 'temp': 'Temperature'}
UNIT_DICT   = {'ph': 'pH', 'oxy': 'umol/L', 'temp': 'C'}

steps.plot_logo_predictions(
    predictions     = snakemake.input['data'],
    out             = snakemake.output['image'],
    title           = (f"{wc['model'].upper()} LOGO predictions vs {TARGET_MAP.get(wc['target'], wc['target'])}\n"
                       f"({wc['feature_type']} {wc['sub_type']}; grouped by {wc['group_factor']})"),
    units           = UNIT_DICT[wc['target']],
    group_label     = wc['group_factor'],
    hist_cmap       = 'viridis',
    density_cmap    = 'inferno_r',
    style           = snakemake.params['style'],
)
logger.info('Done!')
