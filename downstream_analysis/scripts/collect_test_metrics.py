"""Recompute held-out test metrics (with bootstrap CIs) from the raw predictions."""
import os

import polars as pl

from common.loaders import combo_frame, read_predictions
from common.stats import bootstrap_ci, regression_metrics
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TEST_RESULTS = list(snakemake.input["test_results"])
TEST_METRICS = list(snakemake.input["test_metrics"])
OUTPUT = snakemake.output["metrics"]
COMBOS = list(snakemake.params["combos"])
TAXONOMIC = list(snakemake.params["taxonomic"])
STATS = snakemake.params["stats"]

TOLERANCE = 1e-6


def main():
    rows = []
    for combo, results, upstream in zip(COMBOS, TEST_RESULTS, TEST_METRICS):
        preds = read_predictions(results)
        y, p = preds["real"].to_numpy(), preds["pred"].to_numpy()
        row = {**combo, **regression_metrics(y, p),
               **bootstrap_ci(y, p, STATS["n_bootstrap"], STATS["ci_level"], STATS["seed"])}

        # sanity check against what model_training itself reported
        reported = pl.read_csv(upstream)["r2"][0]
        row["r2_reported"] = reported
        if reported is None or abs(reported - row["r2"]) > TOLERANCE:
            logger.warning(f"{combo}: recomputed r2 {row['r2']:.6f} != reported {reported}")
        rows.append(row)

    keys = ["feature_type", "sub_type", "target", "model"]
    table = combo_frame(COMBOS, TAXONOMIC).join(pl.DataFrame(rows), on=keys, how="left")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    table.write_csv(OUTPUT)
    logger.info(f"wrote {OUTPUT} ({table.height} rows)")


if __name__ == "__main__":
    main()
