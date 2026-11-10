# PCA of the selected features (fitted on the training rows, test rows projected), coloured by each group factor and by the label
# (microbiome_ml.steps.plot_pca).
import os

from log_config import configure_logger
from microbiome_ml import steps

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(f"{script_name}] [{snakemake.wildcards}")

wc          = snakemake.wildcards
cfg         = snakemake.params['pca_cfg']
TARGET_MAP  = {'ph': 'pH', 'oxy': 'Oxygen', 'temp': 'Temperature'}
target_name = TARGET_MAP.get(wc['target'], wc['target'])

steps.plot_pca(
    train               = snakemake.input['train'],
    test                = snakemake.input['test'],
    metadata            = snakemake.input['metadata'],
    group_factors       = list(snakemake.params['group_factors']),
    out                 = snakemake.output['image'],
    title               = f"PCA of selected features: {wc['feature_type']} {wc['sub_type']}, {target_name}",
    target_name         = target_name,
    n_components        = int(cfg.get('n_components', 2)),
    scale               = bool(cfg.get('scale', True)),
    top_n               = int(cfg.get('top_n_groups', 10)),
    legend_max_levels   = int(cfg.get('legend_max_levels', 12)),
    other_colour        = cfg.get('other_color', 'lightgrey'),
    clip_percentile     = cfg.get('clip_percentile', 0.5),     # None / 0 disables axis clipping
    style               = snakemake.params['mpl_style'],
)
logger.info('Done!')
