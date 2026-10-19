# init
# ----

# data processing
import polars as pl

# misc i/o
import logging
import os

# logging
# -------
from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger_name = f"{script_name}] [aggregation"
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
VALIDATION_METRICS      = snakemake.input.validation_metrics
LOGO_METRICS_FILE       = snakemake.input.logo_metrics

# outputs
METRICS_CSV             = snakemake.output.metrics_csv
LOGO_METRICS_CSV        = snakemake.output.logo_metrics_csv
TOP_MODELS_CSV          = snakemake.output.top_models_csv

# functions
# ---------

def aggregate_validation_metrics(metrics_files: list) -> pl.DataFrame:
    """
    Aggregate individual validation metrics files into a single DataFrame.
    
    Parameters:
    metrics_files (list): List of paths to individual metrics CSV files
    
    Returns:
    pl.DataFrame: Combined metrics DataFrame
    """
    logger.info(f"Aggregating {len(metrics_files)} validation metrics files...")
    
    all_metrics = []
    for metrics_file in metrics_files:
        try:
            metrics = pl.read_csv(metrics_file)
            all_metrics.append(metrics)
        except Exception as e:
            logger.warning(f"Could not read {metrics_file}: {e}")
            continue
    
    if all_metrics:
        combined_metrics = pl.concat(all_metrics)
        logger.info(f"Combined {len(combined_metrics)} validation records")
        return combined_metrics
    else:
        logger.warning("No valid metrics files found")
        return pl.DataFrame()


def process_logo_metrics(logo_metrics_file: str) -> pl.DataFrame:
    """
    Process LOGO metrics file with filtering logic from the notebook.
    
    Parameters:
    logo_metrics_file (str): Path to logo metrics CSV file
    
    Returns:
    pl.DataFrame: Processed logo metrics
    """
    logger.info("Processing LOGO metrics...")
    
    try:
        logo_metrics = (
            pl.read_csv(logo_metrics_file)
            .filter(
                (pl.col('factor') != 'domain')
                & ~((pl.col('factor') == 'organism') & (pl.col('target') == 'sra_oxy'))
                & (pl.col('feature') != 'genome_features')
            )
            .group_by(['feature', 'target', 'model'])
            .mean()
            .select(['feature', 'target', 'model', 'r2'])
        )
        logger.info(f"Processed {len(logo_metrics)} LOGO metric records")
        return logo_metrics
    except Exception as e:
        logger.error(f"Could not process LOGO metrics: {e}")
        return pl.DataFrame()


def create_top_models(metrics: pl.DataFrame, logo_metrics: pl.DataFrame) -> pl.DataFrame:
    """
    Combine test metrics and LOGO metrics to create top models ranking.
    
    Parameters:
    metrics (pl.DataFrame): Test validation metrics
    logo_metrics (pl.DataFrame): LOGO cross-validation metrics
    
    Returns:
    pl.DataFrame: Combined and ranked top models
    """
    logger.info("Creating top models ranking...")
    
    # Filter test metrics (exclude genome_features as in notebook)
    filtered_metrics = (
        metrics
        .filter(pl.col('feature') != 'genome_features')
        .select(['feature', 'target', 'model', 'r2'])
    )
    
    # Combine metrics (similar to notebook logic)
    top_models = (
        filtered_metrics
        .vstack(logo_metrics)
        .group_by(['feature', 'target', 'model'])
        .mean()  # Average test and LOGO performance
        .select(['feature', 'target', 'model', 'r2'])
        .sort('r2', descending=True)
        .sort('target')  # Secondary sort by target
    )
    
    logger.info(f"Created top models ranking with {len(top_models)} entries")
    return top_models


def main():
    logger.info('Starting final results aggregation...')
    
    # Aggregate validation metrics
    logger.info('Aggregating validation metrics...')
    metrics = aggregate_validation_metrics(VALIDATION_METRICS)
    
    # Process LOGO metrics
    logger.info('Processing LOGO metrics...')
    logo_metrics = process_logo_metrics(LOGO_METRICS_FILE)
    
    # Create top models ranking
    logger.info('Creating top models ranking...')
    top_models = create_top_models(metrics, logo_metrics)
    
    # Create output directories
    logger.info('Creating output directories...')
    os.makedirs(os.path.dirname(METRICS_CSV), exist_ok=True)
    
    # Save aggregated results
    logger.info('Saving aggregated results...')
    
    # Save metrics
    metrics.write_csv(METRICS_CSV)
    
    # Save processed logo metrics 
    logo_metrics.write_csv(LOGO_METRICS_CSV)
    
    # Save top models
    top_models.write_csv(TOP_MODELS_CSV)
    
    logger.info(f'Final results aggregation completed!')
    logger.info(f'Summary:')
    logger.info(f'  - {len(metrics)} total validation metrics')
    logger.info(f'  - {len(logo_metrics)} LOGO metrics')
    logger.info(f'  - {len(top_models)} top model rankings')


if __name__ == '__main__':
    main()