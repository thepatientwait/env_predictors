# init
# ----
import polars as pl
import numpy  as np
import logging
import os
import pickle

from sklearn.metrics            import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats                import pearsonr


from typing                     import Tuple
from sklearn.base               import BaseEstimator

# logging
# -------
from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)


# snakefile parameters
# --------------------
DATA                    = snakemake.input['data']
MODEL_PICKLE            = snakemake.input['model']

MODEL_NAME              = snakemake.params['model']
FEATURE_NAME            = snakemake.params['feature_set']
TARGET                  = snakemake.params['target']

RESULTS                 = snakemake.output['results']
METRICS                 = snakemake.output['metrics']


# functions
# ---------

# basic functions
def get_training_data(
    data_file:  str
    ) ->        Tuple[pl.DataFrame, pl.Series, pl.Series]:
    """
    Loads the dataset and splits it into features and target.

    Parameters:
    data_file (str): The path to the dataset.

    Returns:
    Tuple[pl.DataFrame, pl.Series, pl.Series]: The features, target, and accession number.
    """
    # Load the dataset into a Polars DataFrame
    df  = pl.read_csv(data_file)

    # Split the dataset into features and target
    X   = df.drop('target', 'acc')
    y   = df['target']
    acc = df['acc']

    return X, y, acc


def load_model(
    filename:       str
    ) ->            BaseEstimator:
    with open(filename, 'rb') as file:
        model = pickle.load(file)

    return model


def get_metrics(
    y_pred:         np.ndarray = None, 
    y:              np.ndarray = None
    ) ->            pl.DataFrame:
    """
    Computes the mean squared error, R^2, Q^2, Pearson correlation coefficient, and p-value.

    Parameters:
    y_pred (np.ndarray):    The predicted target variable.
    y (np.ndarray):         The actual target variable.

    Returns:
    Dict[str, Union[str, float, int]]: A dictionary containing the computed metrics.
    """
    if y_pred is None:
        mae = mse = r2 = q2 = pcc = pval = None

    else:
        # compute metrics
        mae       = mean_absolute_error(y, y_pred)
        mse       = mean_squared_error(y, y_pred)
        r2        = r2_score(y, y_pred)
        q2        = 1 - ((y - y_pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        pcc, pval = pearsonr(y, y_pred, alternative='greater')  

    return pl.DataFrame({
        'model'     : MODEL_NAME,
        'feature'   : FEATURE_NAME,
        'target'    : TARGET,
        'mse'       : mse,
        'r2'        : r2,
        'q2'        : q2,
        'pcc'       : pcc,
        'pval'      : pval,
        'n_samples' : len(y),
        'comment'   : ''
        })

def main():
    logger.info('Loading data...')
    # load data
    X, y, acc       = get_training_data(DATA)
    model           = load_model(MODEL_PICKLE)

    logger.info('Predicting test set...')
    # predict
    y_pred = model.predict(X)

    logger.info('Computing metrics...')
    # compute metrics
    metrics = get_metrics(y_pred, y)
    results = pl.DataFrame({'acc': acc, 'y': y, 'y_pred': y_pred})

    logger.info('Writing results...')
    # write results
    results.write_csv(RESULTS)
    metrics.write_csv(METRICS)

    logger.info('Done!')

if __name__ == '__main__':
    main()
