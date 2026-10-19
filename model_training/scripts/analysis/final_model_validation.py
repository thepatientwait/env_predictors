# init
# ----

# data processing
import polars as pl
import numpy  as np

# misc i/o
import pickle
import logging
import os

# machine learning
from sklearn.metrics        import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base           import BaseEstimator, clone
from scipy.stats            import pearsonr

# typing
from typing import Tuple

# logging
# -------
from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
MODEL_PICKLE            = snakemake.input.model
TEST_DATA               = snakemake.input.test_data
UNANNOTATED_DATA        = snakemake.input.unannotated_data

METRICS_OUTPUT          = snakemake.output.metrics
RESULTS_OUTPUT          = snakemake.output.results
ANNOTATIONS_OUTPUT      = snakemake.output.annotations
FEATURES_OUTPUT         = snakemake.output.features

METADATA_FILE           = snakemake.params.metadata
FEATURE_TYPE            = snakemake.params.feature_type
SUB_TYPE                = snakemake.params.sub_type
TARGET                  = snakemake.params.target
MODEL_NAME              = snakemake.params.model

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


def load_model(
    filename:       str
    ) ->            BaseEstimator:
    with open(filename, 'rb') as file:
        model = pickle.load(file)

    return model


def get_unannotated_data(
    data_file:      str,
    target:         str, 
    metadata_file:  str,
    features:       list
    ) ->            Tuple[pl.DataFrame, pl.Series]:
    """
    Load unannotated data and filter based on metadata.
    
    Parameters:
    data_file (str): Path to the feature data file
    target (str): Target variable name
    metadata_file (str): Path to metadata file 
    features (list): List of features to select
    
    Returns:
    Tuple[pl.DataFrame, pl.Series]: Features and accession numbers
    """
    # Load feature data
    feature_data = pl.read_csv(data_file)
    
    # Load metadata to identify samples without target annotations
    metadata = pl.read_csv(metadata_file)
    
    # Get samples without target annotations (NaN values)
    unannotated_accs = (
        metadata
        .filter(pl.col(target).is_null())
        .select('acc')
        .to_series()
    )
    
    # Filter feature data to unannotated samples and select required features
    unannotated_features = (
        feature_data
        .filter(pl.col('acc').is_in(unannotated_accs))
        .select(['acc'] + features)
    )
    
    X = unannotated_features.drop('acc')
    acc = unannotated_features.select('acc').to_series()
    
    return X, acc


def get_final_application_data(
    data_file:      str,
    target:         str,
    metadata_file:  str,
    features:       list
    ) ->            Tuple[pl.DataFrame, pl.Series, pl.DataFrame, pl.Series, pl.Series]:
    """
    Build datasets for final-application annotations:
    - labeled features/targets for retraining + real-value annotations
    - unlabeled features for prediction annotations

    Returns:
    Tuple[
        X_labeled,
        y_labeled,
        X_unlabeled,
        acc_unlabeled,
        acc_labeled
    ]
    """
    feature_data = pl.read_csv(data_file)
    metadata = pl.read_csv(metadata_file).select(['acc', target])

    labeled = (
        feature_data
        .join(
            metadata.filter(pl.col(target).is_not_null()),
            on='acc',
            how='inner',
            coalesce=True,
        )
        .select(['acc'] + features + [target])
    )

    unlabeled = (
        feature_data
        .join(
            metadata.filter(pl.col(target).is_null()).select('acc'),
            on='acc',
            how='semi',
        )
        .select(['acc'] + features)
    )

    X_labeled = labeled.select(features).fill_null(0)
    y_labeled = labeled[target]
    acc_labeled = labeled['acc']

    X_unlabeled = unlabeled.select(features).fill_null(0)
    acc_unlabeled = unlabeled['acc']

    return X_labeled, y_labeled, X_unlabeled, acc_unlabeled, acc_labeled


def get_metrics(
    y_pred:         np.ndarray, 
    y:              np.ndarray,
    model:          str,
    feature:        str,
    target:         str
    ) ->            pl.DataFrame:
    """
    Computes the mean squared error, R^2, Q^2, Pearson correlation coefficient, and p-value.

    Parameters:
    y_pred (np.ndarray):    The predicted target variable.
    y (np.ndarray):         The actual target variable.
    model (str):            Model name
    feature (str):          Feature name  
    target (str):           Target name

    Returns:
    pl.DataFrame: A DataFrame containing the computed metrics.
    """
    # compute metrics
    mae       = mean_absolute_error(y, y_pred)
    mse       = mean_squared_error(y, y_pred)
    r2        = r2_score(y, y_pred)
    q2        = 1 - ((y - y_pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    pcc, pval = pearsonr(y, y_pred, alternative='greater')

    return pl.DataFrame({
        'model'     : [model],
        'feature'   : [feature],
        'target'    : [target],
        'mse'       : [mse],
        'mae'       : [mae],
        'r2'        : [r2],
        'q2'        : [q2],
        'pcc'       : [pcc],
        'pval'      : [pval],
        'n_samples' : [len(y)]
        })


def main():
    logger.info('Starting final model validation...')
    
    # Load test data and model
    logger.info('Loading test data and model...')
    X, y, acc = get_training_data(TEST_DATA)
    model = load_model(MODEL_PICKLE)
    features = X.columns  # Get feature list for unannotated data
    
    # Make predictions on test data
    logger.info('Making predictions on test data...')
    y_pred = model.predict(X)
    
    # Compute metrics
    logger.info('Computing metrics...')
    feature_name = f"{SUB_TYPE}"  # Use sub_type as feature name
    metrics = get_metrics(y_pred, y, MODEL_NAME, feature_name, TARGET)
    
    # Create results dataframe
    results = pl.DataFrame({
        'acc': acc, 
        'real': y, 
        'pred': y_pred
    })
    
    # Build final-application annotations from retrained model
    logger.info('Preparing final-application annotation data...')
    try:
        X_labeled, y_labeled, X_unann, acc_unann, acc_labeled = get_final_application_data(
            UNANNOTATED_DATA,
            TARGET,
            METADATA_FILE,
            features,
        )

        logger.info('Retraining model on all labeled samples for final application...')
        final_model = clone(model)
        final_model.fit(X_labeled.to_numpy(), y_labeled.to_numpy())

        logger.info('Predicting unlabeled samples with retrained model...')
        new_predictions = final_model.predict(X_unann.to_numpy())

        pred_annotations = pl.DataFrame({
            'acc': acc_unann,
            'value': new_predictions,
            'real_or_pred': ['pred'] * len(new_predictions)
        })

        real_annotations = pl.DataFrame({
            'acc': acc_labeled,
            'value': y_labeled,
            'real_or_pred': ['real'] * len(y_labeled)
        })

        annotations = pred_annotations.vstack(real_annotations)
        
    except Exception as e:
        logger.warning(f"Could not build final-application annotations: {e}")
        annotations = pl.DataFrame({
            'acc': acc,
            'value': y,
            'real_or_pred': ['real'] * len(y)
        })
    
    # Create features info
    feature_info = pl.DataFrame({
        'feature_name': features,
        'feature_type': [FEATURE_TYPE] * len(features),
        'sub_type': [SUB_TYPE] * len(features),
        'target': [TARGET] * len(features),
        'model': [MODEL_NAME] * len(features)
    })
    
    # Save outputs
    logger.info('Saving outputs...')
    
    # Create output directories
    os.makedirs(os.path.dirname(METRICS_OUTPUT), exist_ok=True)
    os.makedirs(os.path.dirname(RESULTS_OUTPUT), exist_ok=True) 
    os.makedirs(os.path.dirname(ANNOTATIONS_OUTPUT), exist_ok=True)
    os.makedirs(os.path.dirname(FEATURES_OUTPUT), exist_ok=True)
    
    # Save files
    metrics.write_csv(METRICS_OUTPUT)
    
    results.write_csv(RESULTS_OUTPUT)
    annotations.write_csv(ANNOTATIONS_OUTPUT)
        
    feature_info.write_csv(FEATURES_OUTPUT)
    
    logger.info('Final model validation completed!')


if __name__ == '__main__':
    main()