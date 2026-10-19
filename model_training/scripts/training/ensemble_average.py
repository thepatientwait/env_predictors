# init
# ----
import polars               as pl
import numpy                as np

import os
from sklearn.metrics    import r2_score

from glob               import glob

# typing
from typing             import List, Tuple

# logging
# -------
from log_config         import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards   = str(snakemake.wildcards)
logger_name = f"{script_name}] [{wildcards}"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
PREDICTIONS           = snakemake.input['predictions']

ENSEMBLE_PREDICTIONS  = snakemake.output['ensemble_predictions']


# functions
# ---------
def get_predictions(
    pred_dirs:    List[str]
    ) ->          Tuple[List[pl.DataFrame], List[str]]:
    """
    Loads the predictions from a file.

    Parameters:
    preds (str): The path to the predictions.

    Returns:
    pl.DataFrame: The predictions.
    """
    # Load the predictions

    # uncomment to include all files in the grid_search directory
    # pred_dirs = glob("grid_search/*.csv")

    preds = [pl.read_csv(pred) for pred in pred_dirs]
    names = [os.path.basename(pred).split('.')[0] for pred in pred_dirs]

    return preds, names

def test_accuracy(
    preds:  pl.DataFrame
    ) ->    float:
    """
    Calculates the accuracy of the predictions.

    Parameters:
    preds (pl.DataFrame): The predictions.

    Returns:
    float: The accuracy of the predictions.
    """
    # get the r2 score
    preds = preds.drop_nulls()
    r2 = r2_score(preds['real'], preds['pred'])

    return r2

def get_accuracy_list(
    preds:  List[pl.DataFrame]
    ) ->    List[float]:
    """
    Calculates the accuracy of the predictions.

    Parameters:
    preds (List[pl.DataFrame]): The predictions.

    Returns:
    List[float]: The accuracy of the predictions.
    """
    # get the r2 score
    accuracy_list = [test_accuracy(pred) for pred in preds]

    return accuracy_list

def generate_ensemble_predictions(
    predictions_list:   List[pl.DataFrame],
    accuracy_list:      List[float],
    names:              List[str]
    ) ->                pl.DataFrame:
    """
    Iteratively generates ensemble predictions by averaging.
    Starting with the most accurate model, the predictions are averaged with the next most accurate model.
    Then the new predictions are tested for improved accuracy.
    If the accuracy improves, the new predictions are used as the base for the next model.
    This process is repeated until no further improvement is observed.

    Parameters:
    preds (List[pl.DataFrame]): The predictions.

    Returns:
    pl.DataFrame: The combined predictions.
    """
    # sort the predictions list using the accuracy list
    sorted_predictions                      = sorted(zip(accuracy_list, predictions_list, names), key=lambda pair: pair[0], reverse=True)
    accuracy_list, predictions_list, names  = zip(*sorted_predictions)

    # get the best model
    best_model          = predictions_list[0]
    predictions_list    = predictions_list[1:]

    # get the best accuracy
    best_accuracy       = accuracy_list[0]
    accuracy_list       = accuracy_list[1:]

    logger.info(
        f"\nBest single model: {names[0]}"
        f"\nAccuracy: {best_accuracy:>14.3f}"
    )

    models_used = [names[0]]
    names       = names[1:]

    # iterate over the remaining models
    for predictions, accuracy, name in zip(predictions_list, accuracy_list, names):
        # get the combined predictions
        combined_predictions = (
            best_model
            .join(predictions, on='acc', how='outer', suffix='_')
            .select(
                pl.col('acc'),
                pl.coalesce('real', 'real_').alias('real'),
                (      
                   (pl.coalesce('pred', 'pred_') 
                +   pl.col('pred_')) 
                /   2               
                    ).alias('pred'))
            )

        # get the combined accuracy
        combined_accuracy = test_accuracy(combined_predictions)

        # if the combined accuracy is better, use the combined predictions as the base
        if combined_accuracy > best_accuracy:
            best_model      = combined_predictions
            best_accuracy   = combined_accuracy

            models_used.append(name)

    if len(models_used) == 1:
        logger.info(f"No improvement over single model: {models_used[0]}")
    else:
        logger.info(
            f"\nNumber of models combined: {len(models_used)}"
            f"\nModels used:\n\t" + ',\n\t'.join(models_used))

    return best_model, best_accuracy, models_used

def main():
    logger.info("Starting ensemble averaging...")
    # Load the predictions
    preds, names = get_predictions(PREDICTIONS)

    # Get the accuracy of the predictions
    accuracy_list = get_accuracy_list(preds)

    # Generate the ensemble predictions
    ensemble_predictions, ensemble_accuracy, models_used = generate_ensemble_predictions(preds, accuracy_list, names)

    # Save the ensemble predictions
    ensemble_predictions.write_csv(ENSEMBLE_PREDICTIONS)

    logger.info(f"Wrote ensemble predictions to {ENSEMBLE_PREDICTIONS}")
    logger.info(f"Ensemble accuracy: {ensemble_accuracy:.3f}")


if __name__ == '__main__':
    main()