# init
# ----
import polars   as pl
import numpy    as np

import os
import yaml
import pickle

from sklearn.model_selection    import GridSearchCV, cross_val_predict
from importlib                  import import_module
from scipy.stats                import gaussian_kde
from scipy.stats                import pearsonr
from sklearn.metrics            import mean_squared_error, r2_score, mean_absolute_error

# typing
from typing                     import Tuple, Any
from sklearn.base               import BaseEstimator
from pandas                     import DataFrame
from numpy                      import ndarray

from sklearn.model_selection import KFold
from joblib import Parallel, delayed
import numpy as np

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
TEST_DATA       = snakemake.input.get('test_data')

MODEL           = snakemake.wildcards['model']
THREADS         = snakemake.threads

PICKLE_FILE     = snakemake.output['pickle']
HYPERPARAMS     = snakemake.output['hyperparams']
PREDICTIONS     = snakemake.output['predictions']
VALIDATION_RESULTS = snakemake.output.get('validation_results')
VALIDATION_METRICS = snakemake.output.get('validation_metrics')

PARAMS          = snakemake.config[MODEL]

TARGET          = snakemake.wildcards.get('target', '')
FEATURE_TYPE    = snakemake.wildcards.get('feature_type', '')
SUB_TYPE        = snakemake.wildcards.get('sub_type', '')

# functions
# ---------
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


def get_model(
    model_name:     str
    ) ->            BaseEstimator:
    """
    Returns an instance of the specified model.

    Parameters:
    model_name (str): The name of the model.

    Returns:
    BaseEstimator: An instance of the specified model.
    """
    model_classes = {
        'rf'  : ('sklearn.ensemble',        'RandomForestRegressor'),
        'gb'  : ('sklearn.ensemble',        'GradientBoostingRegressor'),
        'en'  : ('sklearn.linear_model',    'ElasticNet'),
        'mlp' : ('sklearn.neural_network',  'MLPRegressor')
    }

    module_name, class_name     = model_classes[model_name]
    module                      = import_module(module_name)
    ModelClass                  = getattr(module, class_name)

    return ModelClass()

def get_sample_weights(
    y:              pl.Series
    ) ->            pl.Series:
    """
    Returns the sample weights based off inverse KDE densities for the dataset.

    Parameters:
    y (pl.Series): The target.

    Returns:
    pl.Series: The sample weights.
    """
    # calculate the KDE densities
    data                    = y.to_numpy()
    kde                     = gaussian_kde(data)
    densities               = kde.evaluate(data)

    # calculate the reciprocal densities
    reciprocal_densities    = 1.0 / densities

    # normalize the reciprocal densities to the range [1, 10]
    min_val                 = 1
    max_val                 = 10

    normalized_reciprocal_densities = (
            (reciprocal_densities - np.min(reciprocal_densities)) 
        *   (max_val - min_val) 
        /   (np.max(reciprocal_densities) - np.min(reciprocal_densities)) 
        +   min_val
        )

    return pl.Series(normalized_reciprocal_densities)

def perform_grid_search(
    X:              pl.DataFrame,
    y:              pl.Series,
    model_object:   BaseEstimator, 
    params:         dict
    ) ->            Tuple[dict, BaseEstimator]:
    """
    Performs a cross-validation grid search on the specified model.

    Parameters:
    model_object (BaseEstimator):   The model to perform the grid search on.
    params       (dict):            The parameters to use in the grid search.

    Returns:
    Tuple[dict, BaseEstimator]:     The best parameters found in the grid search and the best model.
    """
    grid_search = GridSearchCV(
        model_object, params,
        cv=5, n_jobs=THREADS, refit=True)

    grid_search.fit(X, y)
    best_params = grid_search.best_params_
    best_model  = grid_search.best_estimator_

    logger.info(f'Best hyperparameters: {best_params}')
    logger.info(f'Mean cross-validation score: {grid_search.best_score_}\n')

    return best_params, best_model


def perform_predictions(
    X:              pl.DataFrame,
    y:              pl.Series,
    model_object:   BaseEstimator, 
    best_params:    dict
    ) ->            ndarray:
    """
    Performs predictions using the best model.

    Parameters:
    model_object (BaseEstimator): The best model.
    best_params (dict): The best parameters.

    Returns:
    ndarray: The predictions.
    """

    y_pred = cross_val_predict(
        model_object.set_params(**best_params), X, y, 
        cv=10, n_jobs=THREADS)
        
    return y_pred


def get_metrics(
    y:              pl.Series,
    y_pred:         ndarray
    ) ->            pl.DataFrame:
    y_array = y.to_numpy()
    mae = mean_absolute_error(y_array, y_pred)
    mse = mean_squared_error(y_array, y_pred)
    r2 = r2_score(y_array, y_pred)
    q2 = 1 - ((y_array - y_pred) ** 2).sum() / ((y_array - y_array.mean()) ** 2).sum()
    pcc, pval = pearsonr(y_array, y_pred, alternative='greater')

    return pl.DataFrame({
        'model': MODEL,
        'feature': f'{FEATURE_TYPE}/{SUB_TYPE}',
        'target': TARGET,
        'mse': mse,
        'r2': r2,
        'q2': q2,
        'pcc': pcc,
        'pval': pval,
        'n_samples': len(y),
        'comment': 'held-out validation'
    })


def save_results(
    best_params:    dict, 
    best_model:     BaseEstimator, 
    acc:            pl.Series,
    y:              pl.Series,
    y_pred:         ndarray,
    validation:     Tuple[pl.Series, pl.Series, ndarray] = None
    ) ->            None:
    """
    Writes the best parameters, best model, and predictions to files.

    Parameters:
    best_params (dict): The best parameters.
    best_model (BaseEstimator): The best model.
    y_pred (ndarray): The predictions.
    """

    pl.DataFrame({'acc': acc, 'real': y, 'pred': y_pred}).write_csv(PREDICTIONS)

    with open(HYPERPARAMS, 'w') as f:
        yaml.dump(best_params, f)

    with open(PICKLE_FILE, 'wb') as f:
        pickle.dump(best_model, f)

    if validation is not None:
        validation_acc, validation_y, validation_pred = validation
        pl.DataFrame({
            'acc': validation_acc,
            'real': validation_y,
            'pred': validation_pred
        }).write_csv(VALIDATION_RESULTS)
        get_metrics(validation_y, validation_pred).write_csv(VALIDATION_METRICS)

    logger.info(f"Wrote cv predictions to {PREDICTIONS}")
    logger.info(f"Wrote best parameters to {HYPERPARAMS}")
    logger.info(f"Wrote best model to {HYPERPARAMS}")

# TODO: add metrics
# main
# ----
def main():
    logger.info("Starting cross-validation grid search...")
    logger.info("Reading in the data + model...")
    # load the dataset
    X, y, acc               = get_training_data(DATA)
    # define the machine learning architectures to test
    model_object            = get_model(MODEL)

    logger.info(f"Performing cross-validation grid search on {MODEL}...")
    # perform cross-validation grid search
    best_params, best_model = perform_grid_search(X, y, model_object, PARAMS)

    logger.info(f'Performing predictions...')
    # perform predictions for downstream analysis
    y_pred = perform_predictions(X, y, model_object, best_params)

    validation = None
    if TEST_DATA is not None:
        logger.info('Predicting held-out validation set...')
        validation_X, validation_y, validation_acc = get_training_data(TEST_DATA)
        validation_pred = best_model.predict(validation_X)
        validation = (validation_acc, validation_y, validation_pred)

    logger.info('Writing results to files...')
    # write the best parameters to the output file
    save_results(best_params, best_model, acc, y, y_pred, validation)


if __name__ == '__main__':
    main()
