# init
# ----
# data manipulation
import polars as pl
import numpy as np
import math

# visualisation
import matplotlib.pyplot    as plt
import matplotlib.patches   as patches
import matplotlib.ticker    as ticker
import matplotlib.gridspec  as gridspec
import seaborn              as sns
import cmasher              as cmr
from collections        import Counter
from pandas             import Categorical

# stats
from scipy.stats        import pearsonr, zscore
from sklearn.metrics    import mean_squared_error, r2_score, mean_absolute_error

# i/o, misc
import warnings
import pickle
import os
import sys
import logging

from typing import List, Tuple, Any, Union, Optional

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
DATA            = snakemake.input['data']
VALIDATION_DATA = snakemake.input.get('validation')
METADATA        = snakemake.input['metadata']

MODEL_NAME      = snakemake.wildcards.model
FEATURE_TYPE    = snakemake.wildcards.feature_type
SUB_TYPE        = snakemake.wildcards.sub_type
TARGET          = snakemake.wildcards.target
C_FACTOR        = snakemake.params['c_factor']
MPL_STYLE       = snakemake.params['mpl_style']
STYLE           = snakemake.wildcards.get('style', 'generic')

IMAGE           = snakemake.output['image']

# constants
# ---------
UNIT_DICT = {
    'ph': 'pH',
    'oxy': 'µmol/L',
    'temp': '°C',
}
unit = UNIT_DICT[TARGET]

plt.style.use(MPL_STYLE)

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

def visualise_model_performance(
    predictions:    np.ndarray, 
    values:         np.ndarray, 
    title:          str='Actual vs. Predicted Values',
    units:          str='', 
    density_cmap:   str='inferno_r',
    file_name:      Optional[str]=None
    ) ->            None:
    # Calculating the MSE, R2, MAE, and PCC
    mse, r2, mae, pcc = calculate_metrics(predictions, values)

    figsize = (7, 5)

    fig  = plt.figure(figsize=figsize, constrained_layout=True)
    axs  = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[5, 0.25])

    # creating the scatter plot
    ax   = plt.subplot(axs[0])
    cax1 = plt.subplot(axs[1])

    # # axis properties
    lower_bound, upper_bound, buffer = set_axis_properties(
        ax, predictions, values, units)

    # hexbin plot
    m, b = create_hexbin_plot(
        fig, ax, values, predictions, 
        density_cmap, cax1,
        lower_bound, upper_bound)

    cax1.set_ylabel('Count (log_10)', rotation=270, labelpad=15)

    # title    
    set_title(fig, title, pcc, r2, m, b, mse, mae, len(values))

    plt.savefig(file_name, bbox_inches='tight', dpi=500)


def visualise_cv_and_validation(
    cv_predictions: np.ndarray,
    cv_values:      np.ndarray,
    validation_predictions: np.ndarray,
    validation_values:      np.ndarray,
    title:          str,
    units:          str,
    density_cmap:   str,
    file_name:      str
    ) -> None:
    fig = plt.figure(figsize=(12, 5), constrained_layout=True)
    axs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[5, 0.25, 5, 0.25])

    panels = (
        ('CV', cv_values, cv_predictions, axs[0], axs[1]),
        ('Validation', validation_values, validation_predictions, axs[2], axs[3]),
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
            ha='center', va='center', 
            fontsize='medium', weight='normal')

    fig.suptitle(title, fontsize='large', weight='bold')
    plt.savefig(file_name, bbox_inches='tight', dpi=500)


def main():
    # Load data from Polars dataset
    logger.info('Loading data...')
    predictions     = pl.read_csv(DATA).drop_nulls()
    metadata        = pl.read_csv(METADATA)

    metadata        = predictions.join(metadata, on='acc', how='left') 

    # parse predictions and values
    y               = predictions['real'].to_numpy()
    y_pred          = predictions['pred'].to_numpy()


    if STYLE == 'duo_tone':
        # cmaps
        density_cmap    = 'inferno_r'
        hist_cmap       = 'viridis_r'
    elif STYLE == 'generic':
        density_cmap    = 'inferno'
        hist_cmap       = 'viridis'

    target_map = {
        'ph': 'pH',
        'oxy': 'Oxygen',
        'temp': 'Temperature',
    }

    logger.info('Visualising results...')
    title = f'{MODEL_NAME.upper()} predictions vs {target_map.get(TARGET, TARGET)}\n({FEATURE_TYPE} {SUB_TYPE})'
    if VALIDATION_DATA is None:
        visualise_model_performance(
            predictions=y_pred,
            values=y,
            title=title,
            units=unit,
            density_cmap=density_cmap,
            file_name=IMAGE
            )
    else:
        validation = pl.read_csv(VALIDATION_DATA).drop_nulls()
        visualise_cv_and_validation(
            cv_predictions=y_pred,
            cv_values=y,
            validation_predictions=validation['pred'].to_numpy(),
            validation_values=validation['real'].to_numpy(),
            title=title,
            units=unit,
            density_cmap=density_cmap,
            file_name=IMAGE
            )

    logger.info('Done!')

if __name__ == '__main__':
    main()