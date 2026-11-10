# Cross-validation (and, when given, held-out) predicted vs actual density plot (microbiome_ml.steps.plot_predictions).
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

wc          = snakemake.wildcards
TARGET_MAP  = {'ph': 'pH', 'oxy': 'Oxygen', 'temp': 'Temperature'}
UNIT_DICT   = {'ph': 'pH', 'oxy': 'µmol/L', 'temp': '°C'}
# duo_tone: the print figures; generic: the screen / slide version
DENSITY_CMAP = {'duo_tone': 'inferno_r', 'generic': 'inferno'}[wc.get('style', 'generic')]

steps.plot_predictions(
    predictions     = snakemake.input['data'],
    validation      = snakemake.input.get('validation'),
    out             = snakemake.output['image'],
    title           = f"{wc['model'].upper()} predictions vs {TARGET_MAP.get(wc['target'], wc['target'])}\n({wc['feature_type']} {wc['sub_type']})",
    units           = UNIT_DICT[wc['target']],
    density_cmap    = DENSITY_CMAP,
    style           = snakemake.params['mpl_style'],
)
logger.info('Done!')
