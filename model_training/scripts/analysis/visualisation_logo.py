import os

import matplotlib.pyplot as plt
import polars as pl

from visualisation_functions import visualise_model_performance
from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards = str(snakemake.wildcards)
logger = configure_logger(f"{script_name}] [{wildcards}")

DATA = snakemake.input['data']
MODEL_NAME = snakemake.wildcards['model']
FEATURE_TYPE = snakemake.wildcards['feature_type']
SUB_TYPE = snakemake.wildcards['sub_type']
TARGET = snakemake.wildcards['target']
GROUP_FACTOR = snakemake.wildcards['group_factor']
MPL_STYLE = snakemake.params['style']
IMAGE = snakemake.output['image']

UNIT_DICT = {
    'ph': 'pH',
    'oxy': 'umol/L',
    'temp': 'C',
}
TARGET_MAP = {
    'ph': 'pH',
    'oxy': 'Oxygen',
    'temp': 'Temperature',
}

plt.style.use(MPL_STYLE)


def main():
    logger.info('Loading LOGO predictions...')
    predictions = pl.read_csv(DATA).drop_nulls(subset=['group', 'real', 'pred'])

    if 'group' not in predictions.columns:
        raise ValueError(f"Expected a 'group' column in {DATA}")

    logger.info('Plotting LOGO results grouped by held-out group...')
    visualise_model_performance(
        predictions=predictions['pred'].to_numpy(),
        values=predictions['real'].to_numpy(),
        c=predictions['group'].cast(pl.Utf8),
        title=(
            f'{MODEL_NAME.upper()} LOGO predictions vs '
            f'{TARGET_MAP.get(TARGET, TARGET)}\n'
            f'({FEATURE_TYPE} {SUB_TYPE}; grouped by {GROUP_FACTOR})'
        ),
        units=UNIT_DICT[TARGET],
        hist_cmap='viridis',
        density_cmap='inferno_r',
        cbar_label=GROUP_FACTOR,
    )

    figure = plt.gcf()
    figure.savefig(IMAGE, bbox_inches='tight', dpi=500)
    plt.close(figure)
    logger.info('Done!')


if __name__ == '__main__':
    main()
