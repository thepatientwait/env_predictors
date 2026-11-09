# init
# ----

# data processing
import polars as pl
import numpy  as np

# misc i/o
import yaml
import pickle
import logging
import os

# visualisation
import matplotlib.pyplot as plt
import cmasher           as cmr

# typing
from sklearn.base import BaseEstimator

# logging
# -------
from log_config import configure_logger
from microbiome_ml.train import model_zoo

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
DATA         = snakemake.input['data']
MODEL        = snakemake.input['model']

MODEL_NAME   = snakemake.wildcards.model
FEATURE_TYPE = snakemake.wildcards.feature_type
SUB_TYPE     = snakemake.wildcards.sub_type
TARGET       = snakemake.wildcards.target
MPL_STYLE    = snakemake.params['mpl_style']

IMAGE        = snakemake.output['image']
CSV          = snakemake.output['csv']

# import custom mplstyle
plt.style.use(MPL_STYLE)

# functions
def get_important_features(
    model:                              BaseEstimator, 
    features:                           pl.DataFrame, 
    file_name:                          str
    ) ->                                pl.DataFrame:
    """
    Get the important features from the model and save a bar plot of the top 10 features.

    Parameters:
    model (BaseEstimator):      The trained model.
    features (pl.DataFrame):    The features used to train the model.
    file_name (str):            The path to save the bar plot.

    Returns:
    pl.DataFrame:               The top 10 important features.
    """
    # Get the feature importances from the model
    feature_importances = model_zoo.feature_importance(model)

    logger.debug(f"Feature importances: {feature_importances}")
    logger.debug(f"Features: {features}")
    logger.debug(f"Number of features: {len(features)}, Number of importances: {len(feature_importances)}")

    # Create a DataFrame of the feature importances
    feature_importances_df = (
        pl
        .DataFrame({
            'feature':      features,
            'importance':   feature_importances})
        .sort(by='importance', descending=True)
        .with_columns(
            model       = pl.lit(MODEL_NAME),
            target      = pl.lit(TARGET),
            feature_set = pl.lit(FEATURE_TYPE))
            )

    my_cmap = cmr.take_cmap_colors(
        'viridis_r', 10, cmap_range=(0.2, 0.8))

    feature_names = feature_importances_df['feature'].head(10)
    
    if 'relabund' in FEATURE_TYPE:
        feature_names = (
            feature_names 
            .str.split(';')
            .list.get(-1)
            .str.split('__')
            .list.get(-1)
            .to_list()
            )
    
    feature_importances = feature_importances_df['importance'].to_list()[0:10]

    plt.figure(figsize=[5,5])
    plt.barh(feature_names, feature_importances, color=my_cmap, zorder=2)
    plt.title('Feature Importances')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.grid(axis='y')
    plt.gca().invert_yaxis()

    plt.savefig(file_name, dpi=300, bbox_inches='tight')

    return feature_importances_df

# main
# ----
def main():
    # load data from polars dataset
    logger.info('Loading data...')
    features = pl.read_csv(DATA).drop('target', 'acc').columns

    logger.info('Loading model...')
    with open(MODEL, 'rb') as f:
        model = pickle.load(f)

    logger.info('Finding important features...')
    feature_importances_df = get_important_features(model, features, file_name=IMAGE)
    feature_importances_df.write_csv(CSV)

    logger.info('Done!')

if __name__ == '__main__':
    main()