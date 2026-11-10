# Leave-one-group-in: one figure per group, cross-validation next to the group's holdout
# (microbiome_ml.steps.plot_logi_predictions).
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

wc          = snakemake.wildcards
UNIT_DICT   = {'ph': 'pH', 'oxy': 'µmol/L', 'temp': '°C'}

written = steps.plot_logi_predictions(
    cv_predictions      = snakemake.input['cv_data'],
    holdout_predictions = snakemake.input['holdout_data'],
    out_dir             = snakemake.output['image'],
    title               = f"{wc['model']} predictions vs {wc['target']}\n({wc['feature_type']} {wc['sub_type']}) [{{group}}]",
    units               = UNIT_DICT[wc['target']],
    density_cmap        = 'inferno_r',
    style               = snakemake.params['mpl_style'],
)
logger.info(f'Wrote {len(written)} figures')
