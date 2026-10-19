import glob
import os

import polars as pl

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(script_name)

METRICS_CSV = str(snakemake.input.metrics)
LOGO_METRICS_CSV = str(snakemake.input.logo_metrics)
TOP_MODELS_CSV = str(snakemake.input.top_models)
BEST_WEIGHT_CSV = str(snakemake.input.best_weight)
METADATA_CSV = str(snakemake.input.metadata)

VALIDATION_RESULTS_GLOB = str(snakemake.params.validation_glob)
MARKER = str(snakemake.output.marker)


REQUIRED_COLUMNS = {
    METRICS_CSV: {"model", "feature", "target", "r2"},
    LOGO_METRICS_CSV: {"feature", "target", "model", "r2"},
    TOP_MODELS_CSV: {"target", "feature_type", "feature", "model", "aggregate", "weight", "test_r2", "logo_r2", "combined_r2"},
    BEST_WEIGHT_CSV: {"feature_type", "target", "model", "aggregate", "weight", "combined_r2"},
    METADATA_CSV: {"acc"},
}

TEMP_CANDIDATE_COLUMNS = ["temp", "label~temp", "sra_temp", "geo_temp"]


def _validate_csv(path, required_cols):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required upstream file is missing: {path}")

    df = pl.read_csv(path)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")

    return df.height


def main():
    logger.info("Validating upstream artifacts...")

    row_counts = {}
    for path, cols in REQUIRED_COLUMNS.items():
        row_counts[path] = _validate_csv(path, cols)

    metadata_cols = set(pl.read_csv(METADATA_CSV, n_rows=1).columns)
    if not any(col in metadata_cols for col in TEMP_CANDIDATE_COLUMNS):
        raise ValueError(
            "Metadata is missing a usable temperature column. "
            f"Expected one of: {TEMP_CANDIDATE_COLUMNS}"
        )

    validation_matches = glob.glob(VALIDATION_RESULTS_GLOB)
    if not validation_matches:
        logger.warning("No validation results matched %s", VALIDATION_RESULTS_GLOB)
    else:
        logger.info("Found %d validation result files", len(validation_matches))

    os.makedirs(os.path.dirname(MARKER), exist_ok=True)
    with open(MARKER, "w", encoding="utf-8") as handle:
        handle.write("upstream_validation=ok\n")
        for path, n_rows in row_counts.items():
            handle.write(f"{path}\t{n_rows}\n")

    logger.info("Upstream validation complete")


if __name__ == "__main__":
    main()
