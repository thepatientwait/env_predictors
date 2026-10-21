"""Recompute held-out test metrics (with bootstrap CIs) from the raw predictions."""
import os

import polars as pl

from common.metrics import prediction_metrics_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TEST_RESULTS = list(snakemake.input["test_results"])
TEST_METRICS = list(snakemake.input["test_metrics"])
OUTPUT = snakemake.output["metrics"]
COMBOS = list(snakemake.params["combos"])
TAXONOMIC = list(snakemake.params["taxonomic"])
STATS = snakemake.params["stats"]
TOLERANCE = 1e-6
REPORTED = dict(zip(map(lambda c: (c["feature_type"], c["sub_type"], c["target"], c["model"]), COMBOS), TEST_METRICS))


def check_against_upstream(combo, row):
    """Warn if model_training reported a different R2 than we recompute."""
    reported = pl.read_csv(REPORTED[(combo["feature_type"], combo["sub_type"], combo["target"], combo["model"])])["r2"][0]
    row["r2_reported"] = reported
    if reported is None or abs(reported - row["r2"]) > TOLERANCE:
        logger.warning(f"{combo}: recomputed r2 {row['r2']:.6f} != reported {reported}")


def main():
    table = prediction_metrics_table(COMBOS, TEST_RESULTS, TAXONOMIC, STATS, on_row=check_against_upstream)
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    table.write_csv(OUTPUT)
    logger.info(f"wrote {OUTPUT} ({table.height} rows)")


if __name__ == "__main__":
    main()
