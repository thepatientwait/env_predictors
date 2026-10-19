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
from textwrap           import wrap

# stats
from scipy.stats        import pearsonr, zscore
from sklearn.metrics    import mean_squared_error, r2_score, mean_absolute_error

# i/o, misc
import warnings
import pickle
import os
import sys
import logging

from typing import List, Tuple, Any, Union

# i have to import this to ignore a warning coming from seaborn...
from pandas.errors import PerformanceWarning
warnings.filterwarnings("ignore", category=PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# functions
# --------------------
def custom_formatter(
    x:      float, 
    pos:    int
    ) ->    str:
    """
    Formats tick values with 'k' if they are greater than 1000.

    Parameters:
    x   (float):    The value to format.
    pos (int):      The position of the value.

    Returns:
    str:            The formatted value.
    """
    if x >= 1000:
        return f'{float(x*1e-3):.1f}k'
    else:
        return str(int(x))


def remove_outliers_zscore(
    data:       pl.Series, 
    colours:    Union[None, pl.Series],
    threshold:  float
    ) ->        Tuple[pl.Series, Union[None, List[str]]]:
    """
    Removes outliers from a dataset using the z-score method.
    Used to improve histogram visualisation.

    Parameters:
    data        (pl.Series):                    The dataset to remove outliers from.
    colours     (Union[None, pl.Series]):       The colours associated with the dataset.
    threshold   (float):                        The threshold for the z-score.

    Returns:
    Tuple[pl.Series, Union[None, List[str]]]:   The filtered dataset and colours.
    """
    z_scores        = zscore(data)
    data_filtered   = data[(z_scores < threshold) & (z_scores > -threshold)]

    if colours is None:
        colours_filtered    = None
    else:
        colours             = colours.to_list()
        colours_filtered    = [c for c, z in zip(colours, z_scores) if -threshold < z < threshold]

    return data_filtered, colours_filtered

def calculate_metrics(
    predictions:    np.ndarray, 
    values:         np.ndarray
    ) ->            Tuple[float, float, float, float]:
    """
    Calculates the mean squared error, R2, mean absolute error, and Pearson correlation coefficient.

    Parameters:
    predictions (pl.Series):            The predicted values.
    values      (pl.Series):            The actual values.

    Returns:
    Tuple[float, float, float, float]:  The mean squared error, R2, mean absolute error, and Pearson correlation coefficient.
    """
    mse     = mean_squared_error(values, predictions)
    r2      = r2_score(values, predictions)
    mae     = mean_absolute_error(values, predictions)
    pcc, _  = pearsonr(values, predictions)

    return mse, r2, mae, pcc

def create_hexbin_plot(
    fig:            plt.Figure, 
    ax:             plt.Axes, 
    values:         np.ndarray, 
    predictions:    np.ndarray, 
    cmap:           str, 
    cax:            plt.Axes,
    lower_bound:    float,
    upper_bound:    float
    ) ->            Tuple[float, float]:
    """
    Creates a hexbin plot of the actual vs. predicted values.

    Parameters:
    fig         (plt.Figure):   The figure to plot on.
    ax          (plt.Axes):     The axes to plot on.
    values      (pl.Series):    The actual values.
    predictions (pl.Series):    The predicted values.
    cmap        (str):          The colormap to use.
    cax         (plt.Axes):     The colorbar axes.

    Returns:
    Tuple[float, float]:        The slope and intercept of the regression line.
    """
    # default is continuous cmap
    cmap = cmr.get_sub_cmap(cmap, 0.2, 0.8)

    # create hexbin plot
    hb = ax.hexbin(values, predictions, cmap=cmap, bins='log',
                   zorder=3, gridsize=50, mincnt=1, linewidths=0.2,
                   extent=(lower_bound, upper_bound, lower_bound, upper_bound))
    # add diagonal line
    ax.axline((0, 0), slope=1, color='#7272a1', linestyle='dashed')

    # add colorbar          
    fig.colorbar(
        hb, cax=cax, label='Count (log_10)', 
        drawedges=False, 
        orientation='horizontal' if len(fig.axes) == 4 else 'vertical')

    cax.grid()

    # add regression line
    m, b = np.polyfit(values, predictions, 1)
    ax.plot(values, m*np.array(values, dtype=np.float32) + b, 
            color='red', alpha=0.75, zorder=2, linewidth=4)
    
    # set axis properties
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5))

    return m, b

def set_axis_properties(
    ax:             plt.Axes, 
    predictions:    np.ndarray, 
    values:         np.ndarray, 
    units:          str,
    xlabel:         str,
    ylabel:         str
    ) ->            Tuple[float, float, float]:
    """
    Sets the properties of the axes.

    Parameters:
    ax          (plt.Axes):     The axes to set the properties of.
    predictions (pl.Series):    The predicted values.
    values      (pl.Series):    The actual values.
    units       (str):          The units of the values.

    Returns:
    Tuple[float, float, float]: The lower bound, upper bound, and buffer of the axes.
    """
    # calculate buffer to pad the data
    all_values      = np.concatenate((predictions, values))
    buffer          = np.ptp(all_values) * 0.1    
    # calculate bounds for the axes
    lower_bound     = min(all_values) - buffer
    upper_bound     = max(all_values) + buffer

    # set axis properties
    ax.set_xlim((lower_bound, upper_bound))
    ax.set_ylim((lower_bound, upper_bound))

    # set labels
    ax.set_xlabel(f'{xlabel} ({units})')
    ax.set_ylabel(f'{ylabel} ({units})')

    return lower_bound, upper_bound, buffer


def generate_hist_cmap(
    c:      pl.Series,
    c_list: List[str],
    cmap:   str
    ) ->    Union[plt.cm.ScalarMappable, plt.cm.ScalarMappable]:
    """
    Generates a colormap for the histogram.

    Parameters:
    c       (pl.Series):    The data to use for the colormap.
    cmap    (str):          The colormap to use.

    Returns:
    Union[plt.cm.ScalarMappable, plt.cm.ScalarMappable]: The colormap.
    """

    cmap = cmr.get_sub_cmap(cmap, 0.2, 0.8)
    legend = False

    if c is None:
        return None, None, legend
    if c.dtype == pl.datatypes.Utf8:
        legend      = True
        if len(set(c_list)) > 10:
            cmap    = plt.get_cmap('tab20')
        if len(set(c_list)) > 20:
            most_common     = [item for item, count in Counter(c_list).most_common(20)] + ["Other"]
            c_list          = [item if item in most_common and item != "NA" else "Other" for item in c_list]
            colors          = {label: cmap(idx) for idx, label in zip(np.linspace(0, 1, len(most_common)), most_common)}
            colors["Other"] = (0.6, 0.6, 0.6, 1.0)
            c_list          = Categorical(c_list, categories=most_common, ordered=True)
        else:
            unique          = sorted(set(c_list))
            colors          = [cmap(i) for i in np.linspace(0, 1, len(unique))]
    else:
        c.cast(pl.Int64)
        colors = cmap

    return colors, c_list, legend


def create_histogram(
    fig:            plt.Figure, 
    hax:            plt.Axes, 
    predictions:    np.ndarray, 
    values:         np.ndarray, 
    units:          str, 
    hist_bins:      int, 
    hist_trim:      float, 
    cax:            plt.Axes, 
    c:              pl.Series, 
    cmap:           str, 
    cbar_label:     str
    ) ->            None:
    """
    Creates a histogram of the differences between the actual and predicted values.

    Parameters:
    fig         (plt.Figure):   The figure to plot on.
    hax         (plt.Axes):     The axes to plot on.
    predictions (pl.Series):    The predicted values.
    values      (pl.Series):    The actual values.
    units       (str):          The units of the values.
    hist_bins   (int):          The number of bins to use in the histogram.
    hist_trim   (float):        The threshold for the z-score method.
    cax         (plt.Axes):     The colorbar axes.
    c           (pl.Series):    The data to use for the colorbar.
    cmap        (str):          The colormap to use.
    cbar_label  (str):          The label for the colorbar.

    Returns:
    None
    """
    # calculate the differences
    diff = values - predictions
    if hist_trim:
        diff, c_list = remove_outliers_zscore(diff, c, hist_trim)

    # generate colormap
    palette, hue, legend = generate_hist_cmap(c, c_list, cmap)

    # create histogram
    sns.histplot(
        x=diff, 
        bins=hist_bins,
        hue=hue,
        palette=palette,
        multiple='stack',
        zorder=2, 
        ec=None, 
        alpha=1, 
        legend=legend,
        ax=hax
        )

    # add vertical line at 0
    hax.axvline(x=0, color='#7272a1', linestyle='dashed', zorder=1)

    # set axis properties
    hax.set_xlabel(f'Error [True - Pred] ({units})')
    hax.set_ylabel('')
    hax.yaxis.tick_right()
    hax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    hax.yaxis.set_major_formatter(ticker.FuncFormatter(custom_formatter))
    
    # create colorbar or legend depending on the type of c
    if c is None:
        cax.axis('off')

    elif legend:
        # limit the number of items in the legend to 10 and add line wrapping
        handles = hax.get_legend().legend_handles
        labels  = ['\n'.join(wrap(text.get_text(), 20)) for text in hax.legend_.texts]

        hax.legend(handles[:10], labels[:10])

        # move the legend to the right of the plot
        sns.move_legend(
            hax, "upper left", bbox_to_anchor=(1.15, 1), 
            title=None, frameon=False)

        # turn off the colorbar axis
        cax.axis('off')

    else:
        norm = plt.Normalize(min(c_list), max(c_list))
        cbar_cmap = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        
        cbar = fig.colorbar(
            cbar_cmap, cax=cax, label=cbar_label, 
            drawedges=False, orientation='horizontal')
            
        cax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{int(x)}'))
        cax.grid()


def set_title(fig, title, pcc, r2, m, b, mse, mae, n):
    diagnostics = (
        f'R2: {r2:.3f} | '
        f'PCC: {pcc:.3f} | '
        f'MSE: {mse:.3f} | '
        f'MAE: {mae:.3f} | '
        f'm: {m:.3f} | '
        f'b: {b:.3f} | '
        f'n: {n}')

    fig.text(
        0.5, 1.1, title, ha='center', va='center', 
        fontsize='large', weight='bold')
    fig.text(
        0.5, 1.04, diagnostics, ha='center', va='center', 
        fontsize='medium', weight='normal')


def visualise_model_performance(
    predictions:    np.ndarray, 
    values:         np.ndarray, 
    title:          str='Actual vs. Predicted Values',
    xlabel:         str='Actual Values',
    ylabel:         str='Predicted Values',
    units:          str='', 
    c:              pl.Series=None, 
    hist_cmap:      str='viridis', 
    density_cmap:   str='inferno_r',
    cbar_label:     str=None, 
    hist_trim:      int=4, 
    hist_bins:      int=20, 
    file_name:      str=None
    ) ->            None:
    # Calculating the MSE, R2, MAE, and PCC
    mse, r2, mae, pcc = calculate_metrics(predictions, values)

    if c is None:
        figsize = (10, 5.25)
    elif c.unique().len() == 1:
        figsize = (10, 5.25)
        c       = None
    elif c.dtype == pl.datatypes.Utf8:
        figsize = (12, 6.25)
        c       = c.fill_null('NA').str.replace('N/A', 'NA')
    else:
        figsize = (10, 5.25)
        c       = c.fill_null(0)

    fig  = plt.figure(figsize=figsize, constrained_layout=True)
    axs  = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[5, 0.25])
    
    # creating the scatter plot
    ax   = plt.subplot(axs[0])
    hax  = plt.subplot(axs[1])
    cax1 = plt.subplot(axs[2])
    cax2 = plt.subplot(axs[3])

    # axis properties
    lower_bound, upper_bound, buffer = set_axis_properties(
        ax, 
        predictions, values, 
        units,
        xlabel, ylabel) 
    
    # hexbin plot
    m, b = create_hexbin_plot(
        fig, ax, values, predictions, 
        density_cmap, cax1,
        lower_bound, upper_bound,
        xlabel, ylabel)

    # histogram
    create_histogram(
        fig, hax, predictions, values, 
        units, hist_bins, hist_trim, 
        cax2, c, hist_cmap, cbar_label)

    # title    
    set_title(fig, title, pcc, r2, m, b, mse, mae, len(values))

    plt.show()