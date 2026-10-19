# init
# ----
import polars as pl
import numpy  as np
import yaml
import logging
import os
import sys

import matplotlib.pyplot as plt
import cmasher           as cmr

from sklearn.model_selection    import LeaveOneGroupOut, cross_val_predict, train_test_split
from sklearn.metrics            import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats                import pearsonr

from joblib                     import Parallel, delayed
from importlib                  import import_module
from tqdm                       import tqdm

from typing                     import List, Tuple, Dict, Union
from sklearn.base               import BaseEstimator

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../data_wrangling/scripts')))
from split_data import group_stratified_train_test_split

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
TEST_DATA               = snakemake.input['test_data']
BEST_PARAMS             = snakemake.input['best_params']

MODEL_NAME              = snakemake.wildcards['model']
GROUP_FACTOR            = snakemake.wildcards['group_factor']
TARGET                  = snakemake.wildcards['target']
FEATURE_NAME            = f"{snakemake.wildcards.feature_type}/{snakemake.wildcards.sub_type}"

METADATA                = snakemake.params['metadata']
MPL_STYLE               = snakemake.params['mpl_style']

LOGO_PREDICTIONS        = snakemake.output['predictions']
LOGO_METRICS            = snakemake.output['metrics']
LOGO_IMPORTANCES        = snakemake.output['importances']

LOGI_PREDICTIONS        = snakemake.output['logi_predictions']
LOGI_METRICS            = snakemake.output['logi_metrics']
LOGI_IMPORTANCES        = snakemake.output['logi_importances']
LOGI_HOLDOUT_PREDICTIONS = snakemake.output['logi_holdout_predictions']
LOGI_HOLDOUT_METRICS     = snakemake.output['logi_holdout_metrics']

THREADS                 = snakemake.threads


# import custom mplstyle
plt.style.use(MPL_STYLE)

# functions
# ---------

# basic functions
def get_data(
    data:           Union[str, List[str]],
    metadata:       str,
    group_factor:   str
    ) ->            pl.DataFrame:
    """
    Loads the feature set and metadata from the specified files.

    Parameters:
    data (str):         The path to the feature set.
    metadata (str):     The path to the metadata.
    group_factor (str): The group factor.

    Returns:
    pl.DataFrame: The feature set with the metadata.
    """

    data_files = [data] if isinstance(data, str) else list(data)
    feature_set = pl.concat(
        [pl.read_csv(data_file) for data_file in data_files],
        how='vertical_relaxed',
    ).unique('acc', keep='first')
    metadata = (
        pl
        .read_csv(metadata)
        .select(
            pl.col('acc'), 
            pl.col(group_factor).cast(pl.Utf8),
            )
        )

    # process metadata
    feature_set = feature_set.join(metadata, on='acc', how='inner')

    return feature_set


def get_group_holdout(
    feature_set: pl.DataFrame,
    metadata: pl.DataFrame,
    group_factor: str,
    group: str,
    target: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pl.DataFrame, pl.DataFrame, str, float]:
    """Create a grouped holdout, falling back to sample stratification."""
    group_metadata = metadata.filter(pl.col(group_factor) == group)
    group_feature_set = feature_set.filter(pl.col(group_factor) == group)
    label_column = f'label~{target}'

    group_metadata = group_metadata.select(['acc', 'bioproject', label_column]).drop_nulls()
    group_feature_set = group_feature_set.join(
        group_metadata.select('acc'), on='acc', how='semi')
    sample_count = group_metadata.height
    project_count = group_metadata['bioproject'].n_unique()
    min_projects = 5
    ratio_tolerance = max(0.05, 1 / sample_count) if sample_count else 1.0
    method = 'bioproject_grouped'

    if sample_count < 25:
        raise ValueError(f'only {sample_count} labelled samples; need at least 25')

    use_grouped_split = project_count >= min_projects
    if use_grouped_split:
        partitions = group_stratified_train_test_split(
            group_metadata,
            group_metadata.select(['acc', label_column]),
            label_column,
            'bioproject',
            test_size=test_size,
            seed=seed,
        )
        train_acc = partitions.filter(pl.col(f'{label_column}_partition') == 'train')['acc']
        test_acc = partitions.filter(pl.col(f'{label_column}_partition') == 'test')['acc']
        achieved_fraction = test_acc.len() / sample_count
        use_grouped_split = abs(achieved_fraction - test_size) <= ratio_tolerance
        if not use_grouped_split:
            method = 'sample_stratified_fallback: grouped fraction out of range'
    else:
        method = f'sample_stratified_fallback: only {project_count} bioprojects'

    if not use_grouped_split:
        values = group_metadata[label_column].to_numpy()
        bins = np.linspace(values.min(), values.max(), 11)
        strata = np.digitize(values, bins[1:-1], right=False) if values.min() != values.max() else None
        try:
            train_acc, test_acc = train_test_split(
                group_metadata['acc'].to_list(),
                test_size=test_size,
                random_state=seed,
                stratify=strata,
            )
        except ValueError:
            method = f'sample_random_fallback: insufficient target-bin counts'
            train_acc, test_acc = train_test_split(
                group_metadata['acc'].to_list(),
                test_size=test_size,
                random_state=seed,
            )
        achieved_fraction = len(test_acc) / sample_count

    train_acc = train_acc if isinstance(train_acc, pl.Series) else pl.Series(train_acc)
    test_acc = test_acc if isinstance(test_acc, pl.Series) else pl.Series(test_acc)

    return (
        group_feature_set.filter(pl.col('acc').is_in(train_acc)),
        group_feature_set.filter(pl.col('acc').is_in(test_acc)),
        method,
        achieved_fraction,
    )


def split_data(
    data:           pl.DataFrame, 
    group_factor:   str
    ) ->            Tuple[pl.DataFrame, pl.Series, pl.Series, pl.Series]:
    """
    Splits the data into features and target.

    Parameters:
    data (pl.DataFrame):    The feature set.
    group_factor (str):     The group factor.

    Returns:
    Tuple[pl.DataFrame, pl.Series, pl.Series, pl.Series]: The features, target, accuracy, and groups.
    """

    data = data.drop_nulls(subset=group_factor)

    # Split data into features and target
    X      = data.drop('target', 'acc', group_factor)
    y      = data['target']
    acc    = data['acc'].to_list()
    groups = data[group_factor].to_list()
    
    return X, y, acc, groups


def get_model(
    model_name:     str,
    best_params:    str
    ) ->            BaseEstimator:
    """
    Returns an instance of the specified model.

    Parameters:
    model_name (str):   The name of the model.
    best_params (str):  The path to the best hyperparameters.

    Returns:
    BaseEstimator: An instance of the specified model.
    """

    MODEL_CLASSES = {
        'rf'  : ('sklearn.ensemble',        'RandomForestRegressor'),
        'gb'  : ('sklearn.ensemble',        'GradientBoostingRegressor'),
        'mlp' : ('sklearn.neural_network',  'MLPRegressor')
    }

    module_name, class_name = MODEL_CLASSES[model_name]
    module                  = import_module(module_name)
    ModelClass              = getattr(module, class_name)

    # load hyperparameters from YAML file
    with open(BEST_PARAMS, 'r') as f:
        hyperparams = yaml.safe_load(f)

    # initialize model with best hyperparameters
    model                   = ModelClass().set_params(**hyperparams)

    return model


def get_metrics(
    y_pred:         np.ndarray = None, 
    y:              np.ndarray = None
    ) ->            Dict[str, Union[str, float, int]]:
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

    return {
        'model'     : MODEL_NAME,
        'feature'   : FEATURE_NAME,
        'target'    : TARGET,
        'factor'    : GROUP_FACTOR,
        'mse'       : mse,
        'r2'        : r2,
        'q2'        : q2,
        'pcc'       : pcc,
        'pval'      : pval,
        'n_samples' : 0 if y is None else len(y),
        'comment'   : ''
        }


def get_important_features(
    model:                              BaseEstimator, 
    features:                           pl.Series, 
    group:                              str,
    group_factor:                       str
    ) ->                                pl.DataFrame:
    """
    Returns the feature importances from the model.

    Parameters:
    model (BaseEstimator):              The model.
    features (pl.Series):               The features.
    group (str):                        The group.
    group_factor (str):                 The group factor.

    Returns:
    pl.DataFrame: The feature importances.
    """

    # Get the feature importances from the model
    feature_importances = model.feature_importances_

    # Create a DataFrame of the feature importances
    feature_importances_df = (
        pl.DataFrame({
            'model'         : MODEL_NAME,
            'feature'       : FEATURE_NAME,
            'target'        : TARGET,
            'factor'        : GROUP_FACTOR,
            'group'         : group,
            'feature'       : features,
            'importance'    : feature_importances})
        .sort(by='importance', descending=True)
        )

    if group is None:
        feature_importances_df = feature_importances_df.drop('group')

    return feature_importances_df

# logo
def leave_one_group_out(
    feature_set:    pl.DataFrame,
    model:          BaseEstimator,
    group_factor:   str
    ) ->            None:
    """
    Performs leave one group out (logo) cross-validation.

    Parameters:
    feature_set (pl.DataFrame): The feature set.
    group_factor (str):         The group factor.
    """

    # split data into features and target
    X, y, acc, groups   = split_data(feature_set, group_factor)
    # define logo cross-validation
    logo                = LeaveOneGroupOut()   
    # train model on full dataset using best hyperparameters
    y_pred              = cross_val_predict(model, X, y, cv=logo, groups=groups, n_jobs=THREADS)

    results_dict = {
        'acc'       : acc,
        'group'     : groups,
        'real'      : y,
        'pred'      : y_pred
        }

    results = (
        pl.DataFrame(
            results_dict,
            schema={
                'acc'       : pl.Utf8,
                'group'     : pl.Utf8,
                'real'      : pl.Float64,
                'pred'      : pl.Float64
                })
        )

    # get the feature importances from the model
    model.fit(X, y)
    feature_importances = get_important_features(model, X.columns, None, group_factor)

    # compute metrics
    metrics_dict        = get_metrics(y_pred, y)
    metrics = (
        pl
        .DataFrame(metrics_dict)
        .select(
            pl.col('feature').cast(pl.Utf8), 
            pl.col('target').cast(pl.Utf8), 
            pl.col('model').cast(pl.Utf8), 
            pl.col('factor').cast(pl.Utf8), 
            pl.col('mse').cast(pl.Float64), 
            pl.col('r2').cast(pl.Float64), 
            pl.col('q2').cast(pl.Float64), 
            pl.col('pcc').cast(pl.Float64), 
            pl.col('pval').cast(pl.Float64), 
            pl.col('n_samples').cast(pl.Int32), 
            pl.col('comment').cast(pl.Utf8))
        )
    results.write_csv(LOGO_PREDICTIONS)
    feature_importances.write_csv(LOGO_IMPORTANCES)
    metrics.write_csv(LOGO_METRICS)


# logi


def process_group(
    feature_set:    pl.DataFrame,
    model:          BaseEstimator,
    group_factor:   str,
    group:          str,
    metadata:       pl.DataFrame,
    ) ->    Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Trains the model on a single group and computes the metrics.

    Parameters:
    group (str): The group to train the model on.

    Returns:
    Tuple[pl.DataFrame, pl.DataFrame]: The computed metrics and the feature importances.
    """

    # Split one group into training and bioproject holdout rows.
    single_group_feature_set = feature_set.filter(pl.col(group_factor) == group)
    try:
        training_set, holdout_set, split_method, holdout_fraction = get_group_holdout(
            single_group_feature_set,
            metadata,
            group_factor,
            group,
            TARGET,
        )
    except (KeyError, pl.exceptions.PolarsError, ValueError) as error:
        logger.warning(f'Could not create holdout for {group_factor}={group}: {error}')
        training_set = single_group_feature_set.head(0)
        holdout_set = single_group_feature_set.head(0)
        split_method = f'skipped: {error}'
        holdout_fraction = 0.0

    X, y, acc, _ = split_data(training_set, group_factor)

    # init with blank metrics
    metrics_dict                = get_metrics(y=y)
    feature_importances         = None
    y_pred                      = None
    cv_folds = 10

    # check if there are enough samples
    if len(training_set) < 20:
        metrics_dict['comment'] = 'Not enough samples'

    # check if there is enough variation in the y values
    elif y.n_unique() == 1:
        metrics_dict['comment'] = 'Only one y value'

    else:
        # train on single group to assess how strong the signal is within the group
        cv_folds                = min(cv_folds, len(y))
        y_pred                  = cross_val_predict(model, X, y, cv=cv_folds, n_jobs=THREADS)
        
        # get the feature importances from the model
        model.fit(X, y)
        feature_importances     = get_important_features(model, X.columns, group, group_factor)
        
        # compute metrics
        metrics_dict            = get_metrics(y_pred, y)

    metrics_dict['group']       = group

    metrics = (
        pl.DataFrame(metrics_dict)
            .select(
                pl.col('feature').cast(pl.Utf8), 
                pl.col('target').cast(pl.Utf8), 
                pl.col('model').cast(pl.Utf8), 
                pl.col('factor').cast(pl.Utf8), 
                pl.col('group').cast(pl.Utf8), 
                pl.col('mse').cast(pl.Float64), 
                pl.col('r2').cast(pl.Float64), 
                pl.col('q2').cast(pl.Float64), 
                pl.col('pcc').cast(pl.Float64), 
                pl.col('pval').cast(pl.Float64), 
                pl.col('n_samples').cast(pl.Int32), 
                pl.col('comment').cast(pl.Utf8))
        )

    results_dict = {
            'acc'       : acc,
            'group'     : group,
            'real'      : y,
            'pred'      : y_pred
        }

    results = (
        pl.DataFrame(
            results_dict,
            schema={
                'acc'       : pl.Utf8,
                'group'     : pl.Utf8,
                'real'      : pl.Float64,
                'pred'      : pl.Float64
                })
        )

    holdout_results = pl.DataFrame(schema={
        'acc': pl.Utf8,
        'group': pl.Utf8,
        'real': pl.Float64,
        'pred': pl.Float64,
    })
    holdout_metrics_dict = get_metrics(y=None)
    holdout_metrics_dict['group'] = group
    holdout_metrics_dict['comment'] = split_method

    if holdout_set.height and feature_importances is not None:
        holdout_X, holdout_y, holdout_acc, _ = split_data(holdout_set, group_factor)
        holdout_pred = model.predict(holdout_X)
        holdout_results = pl.DataFrame({
            'acc': holdout_acc,
            'group': group,
            'real': holdout_y,
            'pred': holdout_pred,
        })
        holdout_metrics_dict = get_metrics(holdout_pred, holdout_y)
        holdout_metrics_dict['group'] = group
        holdout_metrics_dict['comment'] = f'{split_method}; fraction={holdout_fraction:.3f}'

    holdout_metrics = (
        pl.DataFrame(holdout_metrics_dict)
        .select(
            pl.col('feature').cast(pl.Utf8),
            pl.col('target').cast(pl.Utf8),
            pl.col('model').cast(pl.Utf8),
            pl.col('factor').cast(pl.Utf8),
            pl.col('group').cast(pl.Utf8),
            pl.col('mse').cast(pl.Float64),
            pl.col('r2').cast(pl.Float64),
            pl.col('q2').cast(pl.Float64),
            pl.col('pcc').cast(pl.Float64),
            pl.col('pval').cast(pl.Float64),
            pl.col('n_samples').cast(pl.Int32),
            pl.col('comment').cast(pl.Utf8),
        )
    )

    holdout_results = holdout_results.with_columns(pl.lit(split_method).alias('split_method'))
    return metrics, feature_importances, results, holdout_metrics, holdout_results

def leave_one_group_in(
    feature_set:    pl.DataFrame,
    model:          BaseEstimator,
    group_factor:   str
    ) ->            None:
    """
    Performs leave one group in (logi) cross-validation.

    Parameters:
    feature_set (pl.DataFrame): The feature set.
    group_factor (str):         The group factor.
    """
    _, _, _, groups                             = split_data(feature_set, group_factor)
    metadata                                    = pl.read_csv(METADATA)

    # group_outputs                               = Parallel(n_jobs=THREADS)(delayed(process_group)(feature_set, model, group_factor, group) for group in set(groups))
    
    group_outputs   = [
            process_group(feature_set, model, group_factor, group, metadata)
        for group 
        in  tqdm(set(groups), position=tqdm._get_free_pos(), desc=f'[{logger_name}]')]

    group_metrics, group_importances, results, holdout_metrics, holdout_results = zip(*group_outputs)

    group_metrics = [
            metric 
        for metric 
        in  group_metrics 
        if  metric is not None]

    group_importances = [
            importance 
        for importance 
        in  group_importances 
        if  importance is not None]

    pl.concat(holdout_metrics, how='diagonal').write_csv(LOGI_HOLDOUT_METRICS)
    pl.concat(holdout_results, how='diagonal').write_csv(LOGI_HOLDOUT_PREDICTIONS)

    pl.concat(group_metrics, how='diagonal') \
      .write_csv(LOGI_METRICS)

    pl.concat(results, how='diagonal') \
      .write_csv(LOGI_PREDICTIONS)
      
    pl.concat(group_importances, how='diagonal') \
      .write_csv(LOGI_IMPORTANCES)

def main():
    logger.info('Starting leave one group out cross validation...')
    logger.info('Loading datasets...')
    # load data
    feature_set     = get_data(DATA, METADATA, GROUP_FACTOR)

    if feature_set[GROUP_FACTOR].n_unique() == 1:
        logger.error(f'Only one group in {GROUP_FACTOR}. Exiting...')
        return

    logger.info('Setting up model...')
    # get the best model from the grid search
    model           = get_model(MODEL_NAME, BEST_PARAMS)

    logger.info(f"Performing leave one group out cross validation on {GROUP_FACTOR}...")
    # define logo cross-validation
    leave_one_group_out(feature_set, model, GROUP_FACTOR)

    logger.info(f"Performing cross validation on each group in {GROUP_FACTOR}...")
    # leave one group in (logi) cross validation to see how strong the signal is within the groups
    leave_one_group_in(feature_set, model, GROUP_FACTOR)

    logger.info('Done!')

if __name__ == '__main__':
    main()
