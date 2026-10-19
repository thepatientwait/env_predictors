# init
# ----
# data manipulation
import polars as pl
import numpy  as np

# visualisation
import matplotlib.pyplot    as plt
import matplotlib.gridspec  as gridspec

# stats
from scipy.stats        import pearsonr, zscore
from sklearn.metrics    import mean_squared_error, r2_score, mean_absolute_error

# i/o, misc
import warnings
import os

from tqdm import tqdm

from typing import List, Tuple, Any, Union

# custom functions from other visualisation script
from visualisation_functions import *

# i have to import this to ignore a warning coming from seaborn...
from pandas.errors import PerformanceWarning
warnings.filterwarnings("ignore", category=PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# logging
# -------
from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
CV_DATA         = snakemake.input['cv_data']
HOLDOUT_DATA    = snakemake.input['holdout_data']
METADATA        = snakemake.input['metadata']

MODEL_NAME      = snakemake.wildcards.model
FEATURE_TYPE    = snakemake.wildcards.feature_type
SUB_TYPE        = snakemake.wildcards.sub_type
TARGET          = snakemake.wildcards.target
GROUP_FACTOR    = snakemake.wildcards.group_factor
C_FACTOR        = snakemake.params['c_factor']
MPL_STYLE       = snakemake.params['mpl_style']

IMAGE_DIR       = snakemake.output['image']


# constants
# ---------
UNIT_DICT = {
    'ph': 'pH',
    'oxy': 'µmol/L',
    'temp': '°C'
}
unit = UNIT_DICT[TARGET]

plt.style.use(MPL_STYLE)

# functions
# ---------

def set_title(fig, title, pcc, r2, m, b, mse, mae, n):
    diagnostics = (
        f'R2: {r2:.3f} | '
        f'PCC: {pcc:.3f} | '
        f'MSE: {mse:.3f} | '
        f'MAE: {mae:.3f}\n'
        f'm: {m:.3f} | '
        f'b: {b:.3f} | '
        f'n: {n}')

    fig.text(
        0.5, 1.14, title, ha='center', va='center',
        fontsize='large', weight='bold')
    fig.text(
        0.5, 1.05, diagnostics, ha='center', va='center',
        fontsize='medium', weight='normal')

def visualise_cv_and_holdout(
    cv_predictions: np.ndarray,
    cv_values: np.ndarray,
    holdout_predictions: np.ndarray,
    holdout_values: np.ndarray,
    title: str,
    units: str,
    density_cmap: str,
    holdout_label: str,
    file_name: str,
) -> None:
    fig = plt.figure(figsize=(12, 5), constrained_layout=True)
    axs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[5, 0.25, 5, 0.25])

    panels = (
        ('CV', cv_values, cv_predictions, axs[0], axs[1]),
        (f'Holdout\n{holdout_label}', holdout_values, holdout_predictions, axs[2], axs[3]),
    )
    for label, values, predictions, plot_slot, cbar_slot in panels:
        ax = plt.subplot(plot_slot)
        cax = plt.subplot(cbar_slot)
        lower_bound, upper_bound, _ = set_axis_properties(
            ax, predictions, values, units)
        m, b = create_hexbin_plot(
            fig, ax, values, predictions, density_cmap, cax,
            lower_bound, upper_bound, orientation='vertical')
        mse, r2, mae, pcc = calculate_metrics(predictions, values)
        ax.set_title(
            f'{label}\nR2: {r2:.3f} | PCC: {pcc:.3f} | '
            f'MSE: {mse:.3f} | MAE: {mae:.3f}\n'
            f'm: {m:.3f} | b: {b:.3f} | n: {len(values)}',
            ha='center', va='center', fontsize='medium', weight='normal')

    fig.suptitle(title, fontsize='large', weight='bold')
    plt.savefig(file_name, bbox_inches='tight', dpi=500)
    plt.close(fig)


def main():
    # Create the output directory
    os.makedirs(IMAGE_DIR, exist_ok=True)

    # Load data from Polars dataset
    logger.info('Loading data...')
    cv_predictions  = pl.read_csv(CV_DATA).drop_nulls(subset=['real', 'pred'])
    holdout_predictions = pl.read_csv(HOLDOUT_DATA).drop_nulls(subset=['real', 'pred'])
    groups          = set(cv_predictions['group'].to_list()) | set(holdout_predictions['group'].to_list())

    # cmaps
    density_cmap    = 'inferno_r'

    logger.info('Visualising results...')
    for group in tqdm(sorted(groups), position=tqdm._get_free_pos(), desc=f'[{logger_name}]'):
        if group in [None, 'N/A', 'NA']:
            continue
        cv_group = cv_predictions.filter(pl.col('group') == group)
        holdout_group = holdout_predictions.filter(pl.col('group') == group)
        if cv_group.is_empty() or holdout_group.is_empty():
            logger.warning(f'Skipping {group}: missing CV or holdout predictions')
            continue

        split_methods = holdout_group.get_column('split_method').unique().to_list()
        holdout_label = '; '.join(str(method) for method in split_methods)
        visualise_cv_and_holdout(
            cv_predictions=cv_group['pred'].cast(pl.Float64).to_numpy(),
            cv_values=cv_group['real'].cast(pl.Float64).to_numpy(),
            holdout_predictions=holdout_group['pred'].cast(pl.Float64).to_numpy(),
            holdout_values=holdout_group['real'].cast(pl.Float64).to_numpy(),
            title=f'{MODEL_NAME} predictions vs {TARGET}\n({FEATURE_TYPE} {SUB_TYPE}) [{group}]',
            units=unit,
            density_cmap=density_cmap,
            holdout_label=holdout_label,
            file_name=IMAGE_DIR + f'/{str(group).replace(" ", "_")}.png',
        )

    logger.info('Done!')

if __name__ == '__main__':
    main()