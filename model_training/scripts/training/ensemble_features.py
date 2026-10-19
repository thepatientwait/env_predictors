# init
# ----
import polars               as pl

import os
from typing             import List

# logging
# -------
from log_config         import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
IMPORTANCES         = snakemake.input['importances']
FEATURE_SETS        = snakemake.input['feature_sets']
ENSEMBLE_FEATURES   = snakemake.output['ensemble_features']

# functions
# ---------
def get_importances(
    imp_dirs:    List[str]
    ) ->          pl.DataFrame:
    """
    Loads the feature importances from a list of files.

    Parameters:
    preds (str): The path to the importances.

    Returns:
    pl.DataFrame: The importances.
    """
    # Load the importances
    imps = pl.concat(
        [pl.read_csv(imp) for imp in imp_dirs],
        how='vertical_relaxed')

    return imps

def get_features(
    feature_sets:   List[str]
    ) ->            pl.DataFrame:
    """
    Loads the feature sets from a list of files.

    Parameters:
    feature_sets (List[str]): The paths to the feature sets.

    Returns:
    pl.DataFrame: The feature sets.
    """
    # Load the first dataframe
    features = pl.read_csv(feature_sets[0])

    # Join the rest of the dataframes
    for feature_set in feature_sets[1:]:
        features = (
            features
            .join(pl.read_csv(feature_set), on='acc', how='full', coalesce=True)
            .with_columns(pl.coalesce('target', 'target_right').alias('target'))
            .drop('target_right')
            )

    return features

def get_top_features(
    importances:    pl.DataFrame,
    feature_sets:   pl.DataFrame
    ) ->            pl.DataFrame:
    """
    Returns the top features from the feature sets.

    Parameters:
    importances (pl.DataFrame): The feature importances.
    feature_sets (pl.DataFrame): The feature sets.

    Returns:
    pl.DataFrame: The top features.
    """
    CUTOFF = 0.05
    # Get the top features
    top_features = (
        importances
        .filter(pl.col('importance') > CUTOFF)
        ['feature'].to_list()
        )

    # Filter the feature sets
    top_features = feature_sets.select(['acc'] + top_features + ['target'])

    return top_features.fill_null(0)

def main():
    logger.info("Getting top features from all feature sets...")
    # Load the feature importances
    importances = get_importances(IMPORTANCES)

    # Load the feature sets
    feature_sets = get_features(FEATURE_SETS)

    # Get the top features
    top_features = get_top_features(importances, feature_sets)

    # Save the top features
    top_features.write_csv(ENSEMBLE_FEATURES)

    logger.info(f"Wrote ensemble features to {ENSEMBLE_FEATURES}")


if __name__ == '__main__':
    main()